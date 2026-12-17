from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from typing import Any

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.algo.evaluation.generalization import (  # noqa: E402
    algorithm as generalization_evaluator,
)
from pm4py.algo.evaluation.simplicity import (  # noqa: E402
    algorithm as simplicity_evaluator,
)
from pm4py.objects.log.obj import EventLog  # noqa: E402
from pm4py.objects.petri_net.utils.check_soundness import (  # noqa: E402
    check_easy_soundness_net_in_fin_marking,
)

from discovery import DiscoveredModel  # noqa: E402

_SOUNDNESS_WORKER = r"""
import json, os, pickle, sys
os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py

with open(sys.argv[1], "rb") as fh:
    net, im, fm = pickle.load(fh)

is_sound, diag = pm4py.check_soundness(net, im, fm)
summary = {}
if isinstance(diag, dict):
    for k, v in diag.items():
        if isinstance(v, (bool, int, float, str)):
            summary[k] = v
        elif isinstance(v, (list, tuple, set, dict)):
            summary[k] = len(v)
print("RESULT_JSON:" + json.dumps({"is_sound": bool(is_sound), "summary": summary}))
"""


@dataclass(frozen=True)
class ModelEvaluation:
    key: str
    label: str
    algorithm: str
    source_log_label: str
    source_n_cases: int
    source_n_variants: int
    n_places: int
    n_transitions: int
    n_visible_transitions: int
    n_invisible_transitions: int
    n_arcs: int
    easy_sound: bool
    soundness_status: str  # "Tak", "Nie", "Tak (z konstrukcji)", "brak wyniku (timeout Xs)", "błąd (...)"
    soundness_bool: bool | None
    soundness_details: dict[str, Any]
    conformance_method: str
    fitness: float | None
    fitting_traces_pct: float | None
    precision: float | None
    precision_method: str
    generalization: float | None
    simplicity: float | None
    f1_fit_prec: float | None
    notes: tuple[str, ...]


def check_soundness_with_timeout(
    net: Any,
    im: Any,
    fm: Any,
    *,
    timeout_seconds: int = 30,
) -> tuple[str, bool | None, dict[str, Any]]:
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as tmp:
            tmp_path = Path(tmp.name)
            pickle.dump((net, im, fm), tmp)

        env = {**os.environ, "PM4PY_SHOW_PROGRESS_BAR": "False"}
        proc = subprocess.run(
            [sys.executable, "-c", _SOUNDNESS_WORKER, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env,
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout).strip().splitlines()
            short = err_tail[-1][:160] if err_tail else f"kod wyjścia {proc.returncode}"
            return f"błąd ({short})", None, {}

        marker = "RESULT_JSON:"
        for line in reversed(proc.stdout.splitlines()):
            if line.startswith(marker):
                payload = json.loads(line[len(marker) :])
                is_sound = bool(payload["is_sound"])
                return ("Tak" if is_sound else "Nie"), is_sound, payload.get("summary", {})
        return "brak wyniku (nieczytelne wyjście)", None, {}
    except subprocess.TimeoutExpired:
        return f"brak wyniku (timeout {timeout_seconds} s)", None, {}
    except Exception as exc:
        return f"błąd ({exc})", None, {}
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _safe_easy_soundness(net: Any, im: Any, fm: Any) -> tuple[bool, str | None]:
    try:
        return bool(check_easy_soundness_net_in_fin_marking(net, im, fm)), None
    except Exception as exc:
        return False, f"Błąd easy soundness: {exc}"


def _compute_f1(fitness: float | None, precision: float | None) -> float | None:
    if fitness is None or precision is None or (fitness + precision) <= 0:
        return None
    return round(2.0 * fitness * precision / (fitness + precision), 4)


def evaluate_model(
    model: DiscoveredModel,
    event_log_complete: EventLog,
    *,
    soundness_timeout: int = 30,
    verify_im_soundness: bool = False,
) -> ModelEvaluation:
    net, im, fm = model.net, model.im, model.fm
    n_places = len(net.places)
    n_transitions = len(net.transitions)
    n_visible = sum(1 for t in net.transitions if t.label is not None)
    n_invisible = n_transitions - n_visible
    n_arcs = len(net.arcs)
    notes: list[str] = []

    easy_sound, easy_err = _safe_easy_soundness(net, im, fm)
    if easy_err:
        notes.append(easy_err)

    if model.sound_by_construction and not verify_im_soundness:
        sound_status = "Tak (z konstrukcji)"
        sound_bool: bool | None = True
        sound_details: dict[str, Any] = {}
    else:
        sound_status, sound_bool, sound_details = check_soundness_with_timeout(
            net, im, fm, timeout_seconds=soundness_timeout
        )

    fitness: float | None = None
    fitting_pct: float | None = None
    conf_method = "brak"

    if easy_sound:
        try:
            fit_res = pm4py.fitness_alignments(event_log_complete, net, im, fm)
            fitness = round(float(fit_res["log_fitness"]), 4)
            fitting_pct = round(
                float(
                    fit_res.get(
                        "percentage_of_fitting_traces",
                        fit_res.get("percFitTraces", 0.0),
                    )
                ),
                2,
            )
            conf_method = "alignments"
        except Exception as exc:
            notes.append(f"Alignments nie powiodły się ({exc}); użyto TBR.")

    if conf_method == "brak":
        if not easy_sound:
            notes.append(
                "Brak easy soundness — użyto odtwarzania znaczników (TBR), "
                "które pomija czynności spoza modelu i może zawyżać fitness."
            )
        try:
            fit_res = pm4py.fitness_token_based_replay(event_log_complete, net, im, fm)
            fitness = round(float(fit_res["log_fitness"]), 4)
            fitting_pct = round(
                float(
                    fit_res.get(
                        "percentage_of_fitting_traces",
                        fit_res.get("percFitTraces", 0.0),
                    )
                ),
                2,
            )
            conf_method = "TBR"
        except Exception as exc:
            notes.append(f"Błąd TBR fitness: {exc}")

    precision: float | None = None
    prec_method = "brak"
    if easy_sound:
        try:
            precision = round(
                float(pm4py.precision_alignments(event_log_complete, net, im, fm)), 4
            )
            prec_method = "alignments"
        except Exception as exc:
            notes.append(f"precision_alignments nie powiodło się ({exc}); próba TBR.")

    if prec_method == "brak":
        try:
            precision = round(
                float(
                    pm4py.precision_token_based_replay(event_log_complete, net, im, fm)
                ),
                4,
            )
            prec_method = "TBR"
        except Exception as exc:
            notes.append(f"Błąd TBR precision: {exc}")

    generalization: float | None = None
    try:
        generalization = round(
            float(generalization_evaluator.apply(event_log_complete, net, im, fm)), 4
        )
    except Exception as exc:
        notes.append(f"Błąd generalization: {exc}")

    simplicity: float | None = None
    try:
        simplicity = round(float(simplicity_evaluator.apply(net)), 4)
    except Exception as exc:
        notes.append(f"Błąd simplicity: {exc}")

    return ModelEvaluation(
        key=model.key,
        label=model.label,
        algorithm=model.algorithm,
        source_log_label=model.source_log_label,
        source_n_cases=model.source_n_cases,
        source_n_variants=model.source_n_variants,
        n_places=n_places,
        n_transitions=n_transitions,
        n_visible_transitions=n_visible,
        n_invisible_transitions=n_invisible,
        n_arcs=n_arcs,
        easy_sound=easy_sound,
        soundness_status=sound_status,
        soundness_bool=sound_bool,
        soundness_details=sound_details,
        conformance_method=conf_method,
        fitness=fitness,
        fitting_traces_pct=fitting_pct,
        precision=precision,
        precision_method=prec_method,
        generalization=generalization,
        simplicity=simplicity,
        f1_fit_prec=_compute_f1(fitness, precision),
        notes=tuple(notes),
    )


def evaluate_all_models(
    models: list[DiscoveredModel],
    event_log_complete: EventLog,
    *,
    soundness_timeout: int = 30,
    verify_im_soundness: bool = False,
) -> list[ModelEvaluation]:
    return [
        evaluate_model(
            m,
            event_log_complete,
            soundness_timeout=soundness_timeout,
            verify_im_soundness=verify_im_soundness,
        )
        for m in models
    ]


def select_best_discovered_model(
    evaluations: list[ModelEvaluation],
    *,
    preferred_key: str | None = None,
) -> tuple[ModelEvaluation | None, str]:
    discovered = [e for e in evaluations if e.key != "normative"]
    if not discovered:
        return None, "Brak odkrytych modeli do porównania."

    if preferred_key is not None:
        for e in discovered:
            if e.key == preferred_key:
                return e, f"Model wybrany ręcznie parametrem --compare-model ({preferred_key})."
        raise ValueError(f"Nieznany klucz modelu --compare-model: {preferred_key!r}")

    def _score_key(e: ModelEvaluation) -> tuple[int, int, float, float]:
        is_sound_ok = 1 if e.soundness_bool is True else 0
        is_aligned = 1 if e.conformance_method == "alignments" else 0
        f1 = e.f1_fit_prec if e.f1_fit_prec is not None else -1.0
        simp = e.simplicity if e.simplicity is not None else 0.0
        return (is_sound_ok, is_aligned, f1, simp)

    best = max(discovered, key=_score_key)
    reason = (
        f"Wybrano automatycznie model '{best.label}' ({best.key}): "
        f"jest poprawny ({best.soundness_status}), oceniany metodą {best.conformance_method} "
        f"i osiąga najwyższe F1(fitness, precyzja) = {best.f1_fit_prec} "
        f"(fitness={best.fitness}, precyzja={best.precision}, "
        f"uogólnienie={best.generalization}, prostota={best.simplicity}). "
        f"To kryterium heurystyczne — w raporcie uzasadnij wybór także pod kątem czytelności modelu."
    )
    return best, reason