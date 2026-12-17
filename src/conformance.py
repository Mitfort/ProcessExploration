from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import os
from typing import Any

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.objects.log.obj import EventLog  # noqa: E402

CONFORMANCE_COST_THRESHOLD = 10000.0

ACTIVITY_GLOSSARY_PL: dict[str, str] = {
    "CR": "rejestracja wniosku i potwierdzenie przyjęcia",
    "T02": "kontrola potwierdzenia przyjęcia",
    "T03": "poprawka potwierdzenia przyjęcia",
    "T04": "decyzja o potwierdzeniu przyjęcia",
    "T05": "wydruk i wysyłka potwierdzenia przyjęcia",
    "T06": "decyzja, czy potrzebna opinia ws. wstrzymania postępowania",
    "T07-1": "opinia wewnętrzna (aspekt 1)",
    "T07-2": "opinia wewnętrzna (aspekt 2)",
    "T07-3": "opinia wewnętrzna (aspekt 3)",
    "T07-4": "opinia wewnętrzna (aspekt 4)",
    "T07-5": "opinia wewnętrzna (aspekt 5)",
    "T08": "przygotowanie i wysłanie prośby o opinię zewnętrzną",
    "T09-1": "opinia zewnętrzna (instytucja 1)",
    "T09-2": "opinia zewnętrzna (instytucja 2)",
    "T09-3": "opinia zewnętrzna (instytucja 3)",
    "T09-4": "opinia zewnętrzna (instytucja 4)",
    "T10": "decyzja, czy wstrzymać postępowanie",
    "T11": "przygotowanie dokumentu X (wezwanie)",
    "T12": "kontrola dokumentu X",
    "T13": "poprawka dokumentu X",
    "T14": "zatwierdzenie dokumentu X",
    "T15": "wydruk dokumentu X",
    "T16": "przygotowanie uzasadnienia raportu Y (wstrzymanie)",
    "T17": "kontrola raportu Y",
    "T18": "poprawka raportu Y",
    "T19": "zatwierdzenie raportu Y",
    "T20": "wydruk raportu Y",
}

SPECIAL_DEVIATION_EXPLANATIONS: dict[tuple[str, ...], str] = {
    ("-T02",): (
        "Pominięcie kontroli potwierdzenia przyjęcia (T02) — wniosek przechodzi dalej "
        "bez wymaganego sprawdzenia potwierdzenia."
    ),
    ("-T06", "-T10"): (
        "Pominięcie całej gałęzi decyzji o wstrzymaniu postępowania (brak T06 i T10)."
    ),
    ("-T04", "-T05"): (
        "Pominięcie decyzji oraz wydruku i wysyłki potwierdzenia przyjęcia (T04, T05)."
    ),
    ("+T16", "+T17", "+T19", "+T20"): (
        "Wykonanie dodatkowego raportu Y o wstrzymaniu (T16, T17, T19, T20) "
        "w sytuacji niedopuszczonej przez model normatywny (np. ponowne lub równoległe zakończenie)."
    ),
    ("+T11", "+T12", "+T14", "+T15"): (
        "Wykonanie dodatkowego dokumentu X / wezwania (T11, T12, T14, T15) "
        "w sytuacji niedopuszczonej przez model normatywny."
    ),
}


@dataclass(frozen=True)
class CaseAlignmentRecord:
    case_id: str
    align_cost: float
    align_fitness: float
    align_conformant: bool
    deviations: tuple[str, ...]
    deviation_set_str: str
    swap_activities: tuple[str, ...]
    tbr_is_fit: bool
    tbr_fitness: float
    tbr_missing_tokens: int
    tbr_remaining_tokens: int
    variant: str


@dataclass(frozen=True)
class MoveSummary:
    move: str
    activity: str
    move_type: str  # "log_only" (+x) | "model_only" (-x)
    total_occurrences: int
    n_cases: int
    share_of_cases_pct: float
    description_pl: str


@dataclass(frozen=True)
class DeviationSetSummary:
    deviation_set_str: str
    moves: tuple[str, ...]
    n_cases: int
    share_of_cases_pct: float
    share_of_nonconformant_pct: float
    has_swap_ambiguity: bool
    swap_activities: tuple[str, ...]
    sample_case_id: str
    sample_case_ids: tuple[str, ...]
    sample_variant: str
    explanation_pl: str


@dataclass(frozen=True)
class SwapAmbiguitySummary:
    n_cases_with_swaps: int
    share_of_nonconformant_pct: float
    by_activity_cases: dict[str, int]


@dataclass(frozen=True)
class TbrComparison:
    align_conformant_cases: int
    align_conformant_pct: float
    align_log_fitness: float
    align_mean_trace_fitness: float
    align_precision: float | None
    align_precision_method: str
    tbr_fit_cases: int
    tbr_fit_pct: float
    tbr_log_fitness: float
    tbr_mean_trace_fitness: float
    both_fit_cases: int
    both_unfit_cases: int
    align_fit_tbr_unfit_cases: int
    align_unfit_tbr_fit_cases: int
    total_missing_tokens: int
    total_remaining_tokens: int
    discordant_samples: list[dict[str, Any]]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ConformanceResult:
    n_cases: int
    comparison: TbrComparison
    top_log_only_moves: list[MoveSummary]
    top_model_only_moves: list[MoveSummary]
    deviation_sets: list[DeviationSetSummary]
    swap_summary: SwapAmbiguitySummary
    case_records: list[CaseAlignmentRecord]


def _activity_desc(code: str, code_to_name: dict[str, str] | None = None) -> str:
    if code in ACTIVITY_GLOSSARY_PL:
        return ACTIVITY_GLOSSARY_PL[code]
    if code_to_name and code in code_to_name:
        return code_to_name[code]
    return code


def explain_deviation_set(
    moves: tuple[str, ...],
    code_to_name: dict[str, str] | None = None,
) -> str:
    if not moves:
        return "Brak odchyleń — przebieg sprawy zgodny z modelem normatywnym."

    if moves in SPECIAL_DEVIATION_EXPLANATIONS:
        return SPECIAL_DEVIATION_EXPLANATIONS[moves]

    plus_cnt = Counter(m[1:] for m in moves if m.startswith("+"))
    minus_cnt = Counter(m[1:] for m in moves if m.startswith("-"))
    parts: list[str] = []

    for act in sorted(set(plus_cnt) & set(minus_cnt)):
        n_pairs = min(plus_cnt[act], minus_cnt[act])
        plus_cnt[act] -= n_pairs
        minus_cnt[act] -= n_pairs
        suffix = f" (×{n_pairs})" if n_pairs > 1 else ""
        parts.append(
            f"zamiana kolejności / złe miejsce zdarzenia {act}{suffix} "
            f"({_activity_desc(act, code_to_name)}) — równoważna kosztowo z przestawieniem sąsiedniego kroku"
        )

    for act in sorted(minus_cnt):
        cnt = minus_cnt[act]
        if cnt > 0:
            suffix = f" (×{cnt})" if cnt > 1 else ""
            parts.append(
                f"pominięcie / brak {act}{suffix} ({_activity_desc(act, code_to_name)})"
            )

    for act in sorted(plus_cnt):
        cnt = plus_cnt[act]
        if cnt > 0:
            suffix = f" (×{cnt})" if cnt > 1 else ""
            parts.append(
                f"nadmiarowe / w złym miejscu {act}{suffix} ({_activity_desc(act, code_to_name)})"
            )

    return "; ".join(parts) + "."


def _extract_deviation_moves(alignment: list[tuple[Any, Any]]) -> list[str]:
    moves: list[str] = []
    for log_move, model_move in alignment:
        if model_move == ">>" and log_move is not None:
            moves.append(f"+{log_move}")
        elif log_move == ">>" and model_move is not None:
            moves.append(f"-{model_move}")
    moves.sort()
    return moves


def _detect_swap_activities(moves: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    plus_set = {m[1:] for m in moves if m.startswith("+")}
    minus_set = {m[1:] for m in moves if m.startswith("-")}
    return tuple(sorted(plus_set & minus_set))


def _compute_alignment_log_fitness(
    event_log: EventLog,
    net: Any,
    im: Any,
    fm: Any,
    align_results: list[dict[str, Any]],
) -> float:
    try:
        from pm4py.algo.evaluation.replay_fitness.variants import (
            alignment_based as align_eval,
        )

        return float(align_eval.evaluate(align_results)["log_fitness"])
    except Exception:
        pass

    if align_results and all("bwc" in r for r in align_results):
        total_cost = sum(float(r["cost"]) for r in align_results)
        total_bwc = sum(float(r["bwc"]) for r in align_results)
        if total_bwc > 0:
            return 1.0 - (total_cost / total_bwc)
        return 1.0 if total_cost == 0 else 0.0

    return float(pm4py.fitness_alignments(event_log, net, im, fm)["log_fitness"])


def _build_move_summaries(
    counter_occ: Counter[str],
    counter_cases: Counter[str],
    move_type: str,
    n_cases: int,
    code_to_name: dict[str, str] | None,
) -> list[MoveSummary]:
    items = sorted(
        counter_occ.items(),
        key=lambda kv: (-counter_cases[kv[0]], -kv[1], kv[0]),
    )
    out: list[MoveSummary] = []
    for move_str, occ in items:
        act = move_str[1:]
        nc = counter_cases[move_str]
        out.append(
            MoveSummary(
                move=move_str,
                activity=act,
                move_type=move_type,
                total_occurrences=int(occ),
                n_cases=int(nc),
                share_of_cases_pct=round(100.0 * nc / n_cases, 2) if n_cases > 0 else 0.0,
                description_pl=_activity_desc(act, code_to_name),
            )
        )
    return out


def run_conformance_analysis(
    event_log: EventLog,
    norm_net: Any,
    norm_im: Any,
    norm_fm: Any,
    *,
    code_to_name: dict[str, str] | None = None,
    compute_precision: bool = True,
) -> ConformanceResult:
    n_cases = len(event_log)
    if n_cases == 0:
        empty_cmp = TbrComparison(
            0, 0.0, 0.0, 0.0, None, "brak", 0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, [], ()
        )
        return ConformanceResult(
            0, empty_cmp, [], [], [], SwapAmbiguitySummary(0, 0.0, {}), []
        )

    align_results = pm4py.conformance_diagnostics_alignments(
        event_log, norm_net, norm_im, norm_fm
    )
    align_log_fitness = _compute_alignment_log_fitness(
        event_log, norm_net, norm_im, norm_fm, align_results
    )

    notes: list[str] = []
    precision: float | None = None
    prec_method = "pominięto"
    if compute_precision:
        try:
            precision = round(
                float(pm4py.precision_alignments(event_log, norm_net, norm_im, norm_fm)),
                4,
            )
            prec_method = "alignments"
        except Exception as exc:
            notes.append(f"precision_alignments nie powiodło się ({exc}); próba TBR.")
            try:
                precision = round(
                    float(
                        pm4py.precision_token_based_replay(
                            event_log, norm_net, norm_im, norm_fm
                        )
                    ),
                    4,
                )
                prec_method = "TBR"
            except Exception as exc2:
                notes.append(f"Błąd precision_token_based_replay: {exc2}")
                prec_method = "brak"

    tbr_results = pm4py.conformance_diagnostics_token_based_replay(
        event_log, norm_net, norm_im, norm_fm
    )
    tbr_agg = pm4py.fitness_token_based_replay(event_log, norm_net, norm_im, norm_fm)
    tbr_log_fitness = float(tbr_agg["log_fitness"])

    log_occ: Counter[str] = Counter()
    log_cases: Counter[str] = Counter()
    model_occ: Counter[str] = Counter()
    model_cases: Counter[str] = Counter()
    dev_set_cases: Counter[tuple[str, ...]] = Counter()
    dev_set_examples: dict[tuple[str, ...], list[str]] = {}
    dev_set_variant: dict[tuple[str, ...], str] = {}
    swap_act_cases: Counter[str] = Counter()
    n_cases_with_swaps = 0

    records: list[CaseAlignmentRecord] = []
    align_fit_count = 0
    tbr_fit_count = 0
    both_fit = 0
    both_unfit = 0
    a_fit_t_unfit = 0
    a_unfit_t_fit = 0
    discordant_samples: list[dict[str, Any]] = []
    total_missing = 0
    total_remaining = 0

    for trace, a_res, t_res in zip(event_log, align_results, tbr_results):
        cid = str(trace.attributes["concept:name"])
        variant = " -> ".join(str(ev["concept:name"]) for ev in trace)

        cost = float(a_res["cost"])
        a_fit = float(a_res.get("fitness", 1.0 if cost < CONFORMANCE_COST_THRESHOLD else 0.0))
        is_conf = cost < CONFORMANCE_COST_THRESHOLD

        moves = _extract_deviation_moves(a_res["alignment"])
        moves_tuple = tuple(moves)
        dev_str = " ".join(moves) if moves else "(zgodna)"
        swap_acts = _detect_swap_activities(moves_tuple)

        if moves:
            seen_plus: set[str] = set()
            seen_minus: set[str] = set()
            for mv in moves:
                if mv.startswith("+"):
                    log_occ[mv] += 1
                    seen_plus.add(mv)
                elif mv.startswith("-"):
                    model_occ[mv] += 1
                    seen_minus.add(mv)
            for mv in seen_plus:
                log_cases[mv] += 1
            for mv in seen_minus:
                model_cases[mv] += 1

            dev_set_cases[moves_tuple] += 1
            ex_list = dev_set_examples.setdefault(moves_tuple, [])
            if len(ex_list) < 3:
                ex_list.append(cid)
            dev_set_variant.setdefault(moves_tuple, variant)

            if swap_acts:
                n_cases_with_swaps += 1
                for act in swap_acts:
                    swap_act_cases[act] += 1

        t_fit = bool(t_res.get("trace_is_fit", False))
        t_fitness = float(t_res.get("trace_fitness", 0.0))
        t_miss = int(t_res.get("missing_tokens", 0))
        t_rem = int(t_res.get("remaining_tokens", 0))
        total_missing += t_miss
        total_remaining += t_rem

        if is_conf:
            align_fit_count += 1
        if t_fit:
            tbr_fit_count += 1

        if is_conf and t_fit:
            both_fit += 1
        elif not is_conf and not t_fit:
            both_unfit += 1
        elif is_conf and not t_fit:
            a_fit_t_unfit += 1
            if len(discordant_samples) < 5:
                discordant_samples.append(
                    {
                        "case_id": cid,
                        "align_conformant": True,
                        "tbr_is_fit": False,
                        "deviations": dev_str,
                        "missing_tokens": t_miss,
                        "remaining_tokens": t_rem,
                        "variant": variant,
                    }
                )
        else:
            a_unfit_t_fit += 1
            if len(discordant_samples) < 5:
                discordant_samples.append(
                    {
                        "case_id": cid,
                        "align_conformant": False,
                        "tbr_is_fit": True,
                        "deviations": dev_str,
                        "missing_tokens": t_miss,
                        "remaining_tokens": t_rem,
                        "variant": variant,
                    }
                )

        records.append(
            CaseAlignmentRecord(
                case_id=cid,
                align_cost=cost,
                align_fitness=round(a_fit, 4),
                align_conformant=is_conf,
                deviations=moves_tuple,
                deviation_set_str=dev_str,
                swap_activities=swap_acts,
                tbr_is_fit=t_fit,
                tbr_fitness=round(t_fitness, 4),
                tbr_missing_tokens=t_miss,
                tbr_remaining_tokens=t_rem,
                variant=variant,
            )
        )

    n_nonconformant = n_cases - align_fit_count
    dev_summaries: list[DeviationSetSummary] = []
    for moves_tuple, cnt in sorted(
        dev_set_cases.items(), key=lambda kv: (-kv[1], " ".join(kv[0]))
    ):
        swaps = _detect_swap_activities(moves_tuple)
        ex_ids = tuple(dev_set_examples[moves_tuple])
        dev_summaries.append(
            DeviationSetSummary(
                deviation_set_str=" ".join(moves_tuple),
                moves=moves_tuple,
                n_cases=int(cnt),
                share_of_cases_pct=round(100.0 * cnt / n_cases, 2),
                share_of_nonconformant_pct=round(100.0 * cnt / n_nonconformant, 2)
                if n_nonconformant > 0
                else 0.0,
                has_swap_ambiguity=bool(swaps),
                swap_activities=swaps,
                sample_case_id=ex_ids[0],
                sample_case_ids=ex_ids,
                sample_variant=dev_set_variant[moves_tuple],
                explanation_pl=explain_deviation_set(moves_tuple, code_to_name),
            )
        )

    comparison = TbrComparison(
        align_conformant_cases=align_fit_count,
        align_conformant_pct=round(100.0 * align_fit_count / n_cases, 2),
        align_log_fitness=round(align_log_fitness, 4),
        align_mean_trace_fitness=round(
            sum(r.align_fitness for r in records) / n_cases, 4
        ),
        align_precision=precision,
        align_precision_method=prec_method,
        tbr_fit_cases=tbr_fit_count,
        tbr_fit_pct=round(100.0 * tbr_fit_count / n_cases, 2),
        tbr_log_fitness=round(tbr_log_fitness, 4),
        tbr_mean_trace_fitness=round(
            sum(r.tbr_fitness for r in records) / n_cases, 4
        ),
        both_fit_cases=both_fit,
        both_unfit_cases=both_unfit,
        align_fit_tbr_unfit_cases=a_fit_t_unfit,
        align_unfit_tbr_fit_cases=a_unfit_t_fit,
        total_missing_tokens=total_missing,
        total_remaining_tokens=total_remaining,
        discordant_samples=discordant_samples,
        notes=tuple(notes),
    )

    swap_summary = SwapAmbiguitySummary(
        n_cases_with_swaps=n_cases_with_swaps,
        share_of_nonconformant_pct=round(
            100.0 * n_cases_with_swaps / n_nonconformant, 2
        )
        if n_nonconformant > 0
        else 0.0,
        by_activity_cases={
            str(k): int(v)
            for k, v in sorted(swap_act_cases.items(), key=lambda kv: (-kv[1], kv[0]))
        },
    )

    return ConformanceResult(
        n_cases=n_cases,
        comparison=comparison,
        top_log_only_moves=_build_move_summaries(
            log_occ, log_cases, "log_only", n_cases, code_to_name
        ),
        top_model_only_moves=_build_move_summaries(
            model_occ, model_cases, "model_only", n_cases, code_to_name
        ),
        deviation_sets=dev_summaries,
        swap_summary=swap_summary,
        case_records=records,
    )