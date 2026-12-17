from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

from cleaning_and_impact import run_cleaning_and_impact
from converter import get_coded_normative_model, to_pm4py_dataframe
from parser import load_dataset
from quality_checks import run_quality_checks

# Liniowy model: CR -> T02 -> T05
LINEAR_PNML = """<?xml version='1.0' encoding='UTF-8'?>
<pnml>
  <net id="net1" type="http://www.pnml.org/version-2009/grammar/pnmlcoremodel">
    <page id="n0">
      <place id="p0">
        <name><text>start</text></name>
        <initialMarking><text>1</text></initialMarking>
      </place>
      <place id="p1"><name><text>p1</text></name></place>
      <place id="p2"><name><text>p2</text></name></place>
      <place id="p3"><name><text>end</text></name></place>
      <transition id="t_cr"><name><text>Confirmation of receipt</text></name></transition>
      <transition id="t_02"><name><text>T02 Check confirmation of receipt</text></name></transition>
      <transition id="t_05"><name><text>T05 Print and send confirmation of receipt</text></name></transition>
      <arc id="a1" source="p0" target="t_cr"/>
      <arc id="a2" source="t_cr" target="p1"/>
      <arc id="a3" source="p1" target="t_02"/>
      <arc id="a4" source="t_02" target="p2"/>
      <arc id="a5" source="p2" target="t_05"/>
      <arc id="a6" source="t_05" target="p3"/>
    </page>
    <finalmarkings>
      <marking>
        <place idref="p3"><text>1</text></place>
      </marking>
    </finalmarkings>
  </net>
</pnml>
"""


def _build_synthetic_dataset(root: Path) -> None:
    opis = {
        "meta": {"name": "Synthetic"},
        "export_time": "2023-06-01 00:00:00",
        "activities": [
            {"code": "CR", "name": "Confirmation of receipt"},
            {"code": "T02", "name": "T02 Check confirmation of receipt"},
            {"code": "T05", "name": "T05 Print and send confirmation of receipt"},
        ],
        "start_activities": ["Confirmation of receipt"],
        "end_activities": ["T05 Print and send confirmation of receipt"],
        "channels": ["Internet", "Desk"],
        "departments": ["General", "Experts"],
        "system_accounts": ["admin1"],
    }
    (root / "opis.json").write_text(json.dumps(opis), encoding="utf-8")
    (root / "model_normatywny.pnml").write_text(LINEAR_PNML, encoding="utf-8")

    (root / "sprawy.csv").write_text(
        "CaseID,Channel,Department,Responsible,Deadline\n"
        "S1,Internet,General,U1,2023-07-01 00:00:00\n"
        "S2,Internet,General,U1,2023-07-01 00:00:00\n"
        "S3,Desk,General,U1,2023-07-01 00:00:00\n"
        "S4,Desk,Experts,U1,2023-07-01 00:00:00\n"
        "S5,Internet,Experts,U1,2023-07-01 00:00:00\n"
        "S6,Internet,General,U1,2023-07-01 00:00:00\n"
        "S7,Internet,General,U1,2023-07-01 00:00:00\n"
        "S8,Internet,General,U1,2023-07-01 00:00:00\n"
        "S9,Internet,General,U1,2023-07-01 00:00:00\n",
        encoding="utf-8",
    )

    cr = "Confirmation of receipt"
    t02 = "T02 Check confirmation of receipt"
    t05 = "T05 Print and send confirmation of receipt"
    rows = [
        # S1: czysta, kompletna, zgodna
        (1, "S1", cr, "2023-01-10 10:00:00", "U1", "G1"),
        (2, "S1", t02, "2023-01-10 10:01:00", "U1", "G1"),
        (3, "S1", t05, "2023-01-10 10:02:00", "U1", "G1"),
        # S2: dokładny duplikat T02 (EventID 6)
        (4, "S2", cr, "2023-01-11 10:00:00", "U1", "G1"),
        (5, "S2", t02, "2023-01-11 10:01:00", "U1", "G1"),
        (6, "S2", t02, "2023-01-11 10:01:00", "U1", "G1"),
        (7, "S2", t05, "2023-01-11 10:02:00", "U1", "G1"),
        # S3: ta sama chwila, ta sama czynność, ale inna grupa -> NIE duplikat, prawdziwy rework
        (8, "S3", cr, "2023-02-01 10:00:00", "U1", "G1"),
        (9, "S3", t02, "2023-02-01 10:01:00", "U1", "G1"),
        (10, "S3", t02, "2023-02-01 10:01:00", "U1", "G2"),
        (11, "S3", t05, "2023-02-01 10:02:00", "U1", "G1"),
        # S4: remis czasowy T05 (EventID 13) i T02 (EventID 14) -> niezgodna, odwrócenie czyni ją zgodną
        (12, "S4", cr, "2023-02-05 10:00:00", "U1", "G1"),
        (13, "S4", t05, "2023-02-05 10:01:00", "U1", "G1"),
        (14, "S4", t02, "2023-02-05 10:01:00", "U1", "G1"),
        # S5: kończy się na T02 (mimo wcześniejszego T05) -> niekompletna
        (15, "S5", cr, "2023-05-20 10:00:00", "U1", "G1"),
        (16, "S5", t05, "2023-05-20 10:01:00", "U1", "G1"),
        (17, "S5", t02, "2023-05-20 10:02:00", "U1", "G1"),
        # S6: wszystkie zdarzenia przez konto z 'test' (wielkość liter nieistotna)
        (18, "S6", cr, "2023-03-01 10:00:00", "TeSt_01", "G1"),
        (19, "S6", t05, "2023-03-01 10:01:00", "TeSt_01", "G1"),
        # S7: częściowo testowa -> NIE powinna zostać usunięta
        (20, "S7", cr, "2023-03-05 10:00:00", "test_helper", "G1"),
        (21, "S7", t02, "2023-03-05 10:01:00", "U1", "G1"),
        (22, "S7", t05, "2023-03-05 10:02:00", "U1", "G1"),
        # S8: niekompletna, wykonana wyłącznie przez konto systemowe admin1
        (23, "S8", cr, "2023-05-25 10:00:00", "admin1", "EMPTY"),
        # S9: kompletna, wykonana wyłącznie przez konto systemowe admin1
        (24, "S9", cr, "2023-04-01 10:00:00", "admin1", "EMPTY"),
        (25, "S9", t02, "2023-04-01 10:01:00", "admin1", "EMPTY"),
        (26, "S9", t05, "2023-04-01 10:02:00", "admin1", "EMPTY"),
    ]
    lines = ["EventID,CaseID,Activity,Timestamp,Resource,Group"]
    lines += [f"{eid},{cid},{act},{ts},{res},{grp}" for eid, cid, act, ts, res, grp in rows]
    (root / "zdarzenia.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TestDataQuality(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        _build_synthetic_dataset(root)
        dataset = load_dataset(root)
        self.desc = dataset.description
        self.raw_log = to_pm4py_dataframe(dataset)
        self.net, self.im, self.fm = get_coded_normative_model(dataset)
        self.quality = run_quality_checks(self.raw_log, self.desc)
        self.impact = run_cleaning_and_impact(
            self.raw_log, self.quality, self.desc, self.net, self.im, self.fm
        )

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_duplicates(self) -> None:
        dup = self.quality.duplicates
        self.assertEqual(dup.n_excess_rows, 1)
        self.assertEqual(dup.dropped_event_ids, frozenset({6}))
        self.assertEqual(dup.by_date_utc, {"2023-01-11": 1})
        self.assertEqual(dup.event_id_gap_summary["min"], 1)

    def test_test_cases_all_vs_partial(self) -> None:
        tc = self.quality.test_cases
        self.assertEqual(tc.case_ids, ("S6",))
        self.assertEqual(tc.partial_test_case_ids, ("S7",))
        self.assertEqual(tc.n_events_raw, 2)

    def test_incomplete_cases(self) -> None:
        inc = self.quality.incomplete_cases
        self.assertEqual(inc.case_ids, ("S5", "S8"))
        self.assertEqual(inc.last_activity_counts, {"CR": 1, "T02": 1})
        self.assertEqual(inc.started_within_30d, 2)

    def test_system_accounts(self) -> None:
        sa = self.quality.system_accounts
        self.assertEqual(sa.total_events, 4)
        self.assertEqual(sa.n_cases_touched, 2)
        detail = sa.details[0]
        self.assertEqual(detail.account, "admin1")
        self.assertEqual(detail.sole_executor_cases, 2)

    def test_timestamp_ties(self) -> None:
        self.assertEqual(self.quality.timestamp_ties_raw.n_tie_groups, 3)
        self.assertEqual(self.quality.timestamp_ties_cleaned_all.n_tie_groups, 2)
        self.assertEqual(
            self.quality.timestamp_ties_cleaned_all.n_groups_same_activity_diff_meta, 1
        )
        self.assertEqual(
            self.quality.timestamp_ties_cleaned_all.n_groups_with_distinct_activities, 1
        )

    def test_impact_and_counterfactuals(self) -> None:
        snaps = {s.key: s for s in self.impact.snapshots}

        self.assertEqual(snaps["raw"].rework_per_activity["T02"], 2)
        self.assertEqual(snaps["no_duplicates"].rework_per_activity["T02"], 1)
        self.assertEqual(snaps["cleaned_all"].n_cases, 8)
        self.assertEqual(snaps["cleaned_complete"].n_cases, 6)
        self.assertEqual(snaps["cleaned_complete"].n_conformant_cases, 4)

        # Usunięcie kont systemowych usuwa jedyną kompletną sprawę S9
        self.assertEqual(self.impact.no_system_dropped_empty_cases, 1)
        self.assertEqual(snaps["complete_no_system"].n_cases, 5)

        # Odwrócenie remisów EventID odwraca zgodność w S4
        self.assertEqual(self.impact.ties_reversed_flipped_conformance_cases, 1)
        self.assertEqual(snaps["complete_ties_reversed"].n_conformant_cases, 5)


if __name__ == "__main__":
    unittest.main()