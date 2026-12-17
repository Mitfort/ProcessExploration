from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import unittest

import pandas as pd

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils import petri_utils

from conformance import explain_deviation_set, run_conformance_analysis
from discovery import dataframe_to_event_log
from time_analysis import compute_deadline_stats, compute_transition_times


def _make_norm_net_with_tau() -> tuple[PetriNet, Marking, Marking]:
    """CR -> (tau | T02) -> T04 -> T05"""
    net = PetriNet("norm_tau")
    p0 = PetriNet.Place("p0")
    p1 = PetriNet.Place("p1")
    p2 = PetriNet.Place("p2")
    p3 = PetriNet.Place("p3")
    p4 = PetriNet.Place("p4")
    net.places.update({p0, p1, p2, p3, p4})

    t_cr = PetriNet.Transition("t_cr", "CR")
    t_tau = PetriNet.Transition("t_tau", None)
    t_02 = PetriNet.Transition("t_02", "T02")
    t_04 = PetriNet.Transition("t_04", "T04")
    t_05 = PetriNet.Transition("t_05", "T05")
    net.transitions.update({t_cr, t_tau, t_02, t_04, t_05})

    petri_utils.add_arc_from_to(p0, t_cr, net)
    petri_utils.add_arc_from_to(t_cr, p1, net)
    petri_utils.add_arc_from_to(p1, t_tau, net)
    petri_utils.add_arc_from_to(t_tau, p2, net)
    petri_utils.add_arc_from_to(p1, t_02, net)
    petri_utils.add_arc_from_to(t_02, p2, net)
    petri_utils.add_arc_from_to(p2, t_04, net)
    petri_utils.add_arc_from_to(t_04, p3, net)
    petri_utils.add_arc_from_to(p3, t_05, net)
    petri_utils.add_arc_from_to(t_05, p4, net)
    return net, Marking({p0: 1}), Marking({p4: 1})


def _make_df() -> pd.DataFrame:
    t0 = datetime(2023, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    rows: list[dict] = []
    eid = 1

    def add_case(cid: str, channel: str, acts_and_offsets_h: list[tuple[str, float]], deadline_h: float) -> None:
        nonlocal eid
        dl = t0 + timedelta(hours=deadline_h)
        for act, off_h in acts_and_offsets_h:
            rows.append(
                {
                    "EventID": eid,
                    "case:concept:name": cid,
                    "concept:name": act,
                    "time:timestamp": t0 + timedelta(hours=off_h),
                    "org:resource": "U1",
                    "org:group": "G1",
                    "case:channel": channel,
                    "case:department": "General",
                    "case:responsible": "U1",
                    "case:deadline": dl,
                }
            )
            eid += 1

    # S1: zgodna z tau (pomija T02), dokładnie w terminie (ostatnie == deadline -> NIE po terminie)
    add_case("S1", "Internet", [("CR", 0), ("T04", 1), ("T05", 2)], deadline_h=2)
    # S2: zgodna z T02, po terminie (+22 h = 0.92 d)
    add_case("S2", "Internet", [("CR", 0), ("T02", 0), ("T04", 1), ("T05", 24)], deadline_h=2)
    # S3: zamiana kolejności T05 i T04 -> (+T04, -T04) albo (+T05, -T05), po terminie
    add_case("S3", "Desk", [("CR", 0), ("T02", 1), ("T05", 2), ("T04", 100)], deadline_h=50)
    # S4: brak T04 (model_only -T04), w terminie
    add_case("S4", "Desk", [("CR", 0), ("T02", 1), ("T05", 2)], deadline_h=10)

    df = pd.DataFrame(rows)
    df["@@index"] = df.index
    return df


class TestConformanceAndTime(unittest.TestCase):
    def setUp(self) -> None:
        self.net, self.im, self.fm = _make_norm_net_with_tau()
        self.df = _make_df()
        self.event_log = dataframe_to_event_log(self.df)

    def test_alignments_tau_swap_and_tbr_matrix(self) -> None:
        res = run_conformance_analysis(
            self.event_log, self.net, self.im, self.fm, compute_precision=False
        )
        cmp = res.comparison
        self.assertEqual(res.n_cases, 4)
        self.assertEqual(cmp.align_conformant_cases, 2)
        self.assertEqual(cmp.align_conformant_pct, 50.0)
        self.assertEqual(
            cmp.both_fit_cases
            + cmp.both_unfit_cases
            + cmp.align_fit_tbr_unfit_cases
            + cmp.align_unfit_tbr_fit_cases,
            4,
        )

        # S1 przechodzi przez tau -> brak odchyleń
        rec_by_id = {r.case_id: r for r in res.case_records}
        self.assertTrue(rec_by_id["S1"].align_conformant)
        self.assertEqual(rec_by_id["S1"].deviations, ())

        # S3: niezależnie od rozstrzygnięcia remisu (+T04 -T04 albo +T05 -T05), wykrywa zamianę
        self.assertFalse(rec_by_id["S3"].align_conformant)
        self.assertEqual(len(rec_by_id["S3"].swap_activities), 1)
        self.assertIn(rec_by_id["S3"].swap_activities[0], {"T04", "T05"})
        self.assertEqual(res.swap_summary.n_cases_with_swaps, 1)

        # S4: brak T04
        self.assertEqual(rec_by_id["S4"].deviations, ("-T04",))

    def test_explainer_polish(self) -> None:
        self.assertIn("T02", explain_deviation_set(("-T02",)))
        self.assertIn("zamiana kolejności", explain_deviation_set(("+T04", "-T04")))

    def test_transition_times_and_skewness(self) -> None:
        rows, buckets, total_days, n_total = compute_transition_times(self.df)
        self.assertEqual(n_total, 11)
        self.assertAlmostEqual(total_days, 132.0 / 24.0, places=4)
        by_pair = {r.pair: r for r in rows}
        # T05 -> T04 występuje raz (S3): 98 h
        self.assertAlmostEqual(by_pair["T05 -> T04"].sum_s, 98 * 3600.0, places=2)
        # T04 -> T05 występuje dwa razy (S1: 1 h, S2: 23 h)
        self.assertEqual(by_pair["T04 -> T05"].count, 2)
        self.assertAlmostEqual(by_pair["T04 -> T05"].median_s, 12 * 3600.0, places=2)
        self.assertAlmostEqual(buckets["0 s (ta sama sekunda)"], round(100.0 / 11.0, 2), places=2)

    def test_deadline_boundary_and_channels(self) -> None:
        n_cases, n_ov, ov_pct, _med, _mean, _max, by_ch, _samples = compute_deadline_stats(
            self.df
        )
        # S1 kończy się dokładnie w Deadline (NIE po terminie); S2 i S3 po terminie
        self.assertEqual(n_cases, 4)
        self.assertEqual(n_ov, 2)
        self.assertEqual(ov_pct, 50.0)
        ch_map = {r.channel: r for r in by_ch}
        self.assertEqual(ch_map["Internet"].n_overdue, 1)
        self.assertEqual(ch_map["Desk"].n_overdue, 1)


if __name__ == "__main__":
    unittest.main()