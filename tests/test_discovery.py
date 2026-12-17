from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
import unittest

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

from pm4py.objects.log.obj import Event as Pm4pyEvent, EventLog, Trace
from pm4py.objects.petri_net.obj import Marking, PetriNet
from pm4py.objects.petri_net.utils import petri_utils
from pm4py.objects.process_tree.obj import Operator, ProcessTree

from discovery import (
    discover_all_models,
    filter_log_min_variant_coverage,
)
from model_evaluation import (
    check_soundness_with_timeout,
    evaluate_all_models,
    evaluate_model,
    select_best_discovered_model,
)
from tree_compare import compare_with_normative_tree


def _make_log(variant_counts: list[tuple[tuple[str, ...], int]]) -> EventLog:
    log = EventLog()
    t0 = datetime(2023, 1, 1, 10, 0, 0, tzinfo=timezone.utc)
    cid = 1
    for variant, count in variant_counts:
        for _ in range(count):
            tr = Trace()
            tr.attributes["concept:name"] = f"S{cid}"
            for i, act in enumerate(variant):
                tr.append(
                    Pm4pyEvent(
                        {
                            "concept:name": act,
                            "time:timestamp": t0 + timedelta(minutes=cid * 10 + i),
                        }
                    )
                )
            log.append(tr)
            cid += 1
    return log


def _make_linear_net() -> tuple[PetriNet, Marking, Marking]:
    net = PetriNet("linear")
    p0 = PetriNet.Place("start")
    p1 = PetriNet.Place("p1")
    p2 = PetriNet.Place("p2")
    p3 = PetriNet.Place("end")
    net.places.update({p0, p1, p2, p3})
    t1 = PetriNet.Transition("t1", "CR")
    t2 = PetriNet.Transition("t2", "T02")
    t3 = PetriNet.Transition("t3", "T05")
    net.transitions.update({t1, t2, t3})
    petri_utils.add_arc_from_to(p0, t1, net)
    petri_utils.add_arc_from_to(t1, p1, net)
    petri_utils.add_arc_from_to(p1, t2, net)
    petri_utils.add_arc_from_to(t2, p2, net)
    petri_utils.add_arc_from_to(p2, t3, net)
    petri_utils.add_arc_from_to(t3, p3, net)
    return net, Marking({p0: 1}), Marking({p3: 1})


def _make_unsound_net() -> tuple[PetriNet, Marking, Marking]:
    """Sieć bez osiągalnego znakowania końcowego — wymusza fallback na TBR."""
    net = PetriNet("broken")
    p0 = PetriNet.Place("start")
    p_dead = PetriNet.Place("dead")
    p_end = PetriNet.Place("end")
    net.places.update({p0, p_dead, p_end})
    t1 = PetriNet.Transition("t1", "CR")
    net.transitions.add(t1)
    petri_utils.add_arc_from_to(p0, t1, net)
    petri_utils.add_arc_from_to(t1, p_dead, net)
    return net, Marking({p0: 1}), Marking({p_end: 1})


class TestDiscoveryAndEvaluation(unittest.TestCase):
    def setUp(self) -> None:
        # 100 spraw: 2 warianty >= 1% (60 + 39) i 1 rzadki wariant (1 = dokładnie 1% albo 2 warianty po 0.5%)
        self.log = _make_log(
            [
                (("CR", "T02", "T05"), 60),
                (("CR", "T02", "T03", "T02", "T04", "T05"), 39),
                (("CR", "T06", "T10", "T11", "T12", "T14", "T15"), 1),
            ]
        )
        # 200 spraw: rzadki wariant ma 1 sprawę (0.5%) -> powinien odpaść przy filtrze >= 1%
        self.log_200 = _make_log(
            [
                (("CR", "T02", "T05"), 120),
                (("CR", "T02", "T03", "T02", "T04", "T05"), 79),
                (("CR", "T06", "T10", "T11", "T12", "T14", "T15"), 1),
            ]
        )

    def test_variant_coverage_filter(self) -> None:
        filtered, summary = filter_log_min_variant_coverage(self.log_200, 0.01)
        self.assertEqual(summary.n_variants_total, 3)
        self.assertEqual(summary.n_variants_kept, 2)
        self.assertEqual(len(filtered), 199)

    def test_discover_and_evaluate_pipeline(self) -> None:
        filtered, _ = filter_log_min_variant_coverage(self.log_200, 0.01)
        norm_tuple = _make_linear_net()
        models = discover_all_models(
            self.log_200,
            filtered,
            norm_tuple,
            noise_thresholds=(0.1, 0.2, 0.3),
        )
        # normatywny + heur + im + 3x imf + alpha_1pct + im_1pct + imf_1pct = 9
        self.assertEqual(len(models), 9)

        evals = evaluate_all_models(models, self.log_200, soundness_timeout=15)
        eval_map = {e.key: e for e in evals}

        self.assertEqual(eval_map["im_full"].fitness, 1.0)
        self.assertEqual(eval_map["im_full"].fitting_traces_pct, 100.0)
        self.assertEqual(eval_map["im_full"].soundness_status, "Tak (z konstrukcji)")
        self.assertEqual(eval_map["normative"].soundness_bool, True)

        best, _ = select_best_discovered_model(evals)
        self.assertIsNotNone(best)
        self.assertNotEqual(best.key, "normative")

    def test_tbr_fallback_when_not_easy_sound(self) -> None:
        from discovery import DiscoveredModel

        broken_net, broken_im, broken_fm = _make_unsound_net()
        m = DiscoveredModel(
            key="broken",
            label="Broken",
            algorithm="Test",
            source_log_label="test",
            source_n_cases=1,
            source_n_variants=1,
            net=broken_net,
            im=broken_im,
            fm=broken_fm,
            tree=None,
            sound_by_construction=False,
        )
        ev = evaluate_model(m, self.log, soundness_timeout=15)
        self.assertFalse(ev.easy_sound)
        self.assertEqual(ev.conformance_method, "TBR")
        self.assertEqual(ev.soundness_bool, False)

    def test_soundness_subprocess_returns_status(self) -> None:
        net, im, fm = _make_linear_net()
        status, ok, _ = check_soundness_with_timeout(net, im, fm, timeout_seconds=15)
        self.assertEqual(status, "Tak")
        self.assertTrue(ok)

    def test_tree_compare_constructs(self) -> None:
        norm_net, norm_im, norm_fm = _make_linear_net()
        target_tree = ProcessTree(
            operator=Operator.SEQUENCE,
            children=[
                ProcessTree(label="CR"),
                ProcessTree(
                    operator=Operator.XOR,
                    children=[ProcessTree(label=None), ProcessTree(label="T02")],
                ),
                ProcessTree(label="T05"),
            ],
        )
        cmp_res = compare_with_normative_tree(
            norm_net,
            norm_im,
            norm_fm,
            "test_imf",
            "IMf test",
            target_tree,
            (norm_net, norm_im, norm_fm),
        )
        self.assertIsNotNone(cmp_res)
        checks = {c["konstrukcja"]: c for c in cmp_res.construct_checks}
        self.assertEqual(checks["Początek procesu (CR)"]["status"], "zgodne")
        self.assertEqual(checks["Kontrola T02"]["status"], "różnica")


if __name__ == "__main__":
    unittest.main()