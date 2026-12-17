from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.objects.log.obj import Event as Pm4pyEvent, EventLog, Trace  # noqa: E402

from converter import export_to_xes  # noqa: E402
from models import DatasetDescription  # noqa: E402
from quality_checks import QualityIssuesReport  # noqa: E402

CONFORMANCE_COST_THRESHOLD = 10000.0


@dataclass(frozen=True)
class SnapshotMetrics:
    key: str
    label: str
    n_events: int
    n_cases: int
    n_variants: int
    n_conformant_cases: int
    conformant_pct: float
    log_fitness: float
    mean_trace_fitness: float
    cases_with_any_rework: int
    rework_any_pct: float
    rework_activity_pairs_sum: int
    rework_per_activity: dict[str, int]


@dataclass(frozen=True)
class CleaningAndImpactResult:
    cleaned_all: pd.DataFrame
    cleaned_complete: pd.DataFrame
    snapshots: list[SnapshotMetrics]
    no_system_dropped_empty_cases: int
    ties_reversed_changed_variant_cases: int
    ties_reversed_flipped_conformance_cases: int
    ties_reversed_flip_samples: list[dict[str, Any]]


class AlignmentCache:
    """Cache'uje koszt i fitness dopasowań po krotce wariantu (kontrola przepływu zależy tylko od niej)."""

    def __init__(self, net: Any, im: Any, fm: Any) -> None:
        self._net = net
        self._im = im
        self._fm = fm
        self._cache: dict[tuple[str, ...], tuple[float, float, float]] = {}

    def ensure_variants(self, variants: set[tuple[str, ...]]) -> None:
        missing = [v for v in sorted(variants) if v not in self._cache]
        if not missing:
            return
        mini_log = EventLog()
        for idx, variant in enumerate(missing):
            trace = Trace()
            trace.attributes["concept:name"] = f"__var_{idx}"
            for act_code in variant:
                trace.append(Pm4pyEvent({"concept:name": act_code}))
            mini_log.append(trace)

        results = pm4py.conformance_diagnostics_alignments(
            mini_log, self._net, self._im, self._fm
        )
        for variant, res in zip(missing, results):
            cost = float(res["cost"])
            bwc = float(res.get("bwc", 0.0))
            fit = float(res.get("fitness", 0.0))
            self._cache[variant] = (cost, bwc, fit)

    def get(self, variant: tuple[str, ...]) -> tuple[float, float, float]:
        return self._cache[variant]


def reindex_log(df: pd.DataFrame, *, tie_event_id_asc: bool = True) -> pd.DataFrame:
    if df.empty:
        return df.copy()
    ordered = df.sort_values(
        ["case:concept:name", "time:timestamp", "EventID"],
        ascending=[True, True, tie_event_id_asc],
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["@@index"] = ordered.index
    return ordered


def _variant_series(df: pd.DataFrame) -> pd.Series:
    return df.groupby("case:concept:name", sort=False)["concept:name"].apply(tuple)


def evaluate_snapshot(
    key: str,
    label: str,
    df: pd.DataFrame,
    cache: AlignmentCache,
) -> tuple[SnapshotMetrics, pd.Series]:
    if df.empty:
        empty_metrics = SnapshotMetrics(
            key=key,
            label=label,
            n_events=0,
            n_cases=0,
            n_variants=0,
            n_conformant_cases=0,
            conformant_pct=0.0,
            log_fitness=0.0,
            mean_trace_fitness=0.0,
            cases_with_any_rework=0,
            rework_any_pct=0.0,
            rework_activity_pairs_sum=0,
            rework_per_activity={},
        )
        return empty_metrics, pd.Series(dtype=object)

    variants_per_case = _variant_series(df)
    unique_variants = set(variants_per_case.tolist())
    cache.ensure_variants(unique_variants)

    total_cases = int(len(variants_per_case))
    total_cost = 0.0
    total_bwc = 0.0
    sum_trace_fit = 0.0
    n_conformant = 0

    for var, cnt in variants_per_case.value_counts().items():
        cost, bwc, fit = cache.get(var)
        count_i = int(cnt)
        total_cost += cost * count_i
        total_bwc += bwc * count_i
        sum_trace_fit += fit * count_i
        if cost < CONFORMANCE_COST_THRESHOLD:
            n_conformant += count_i

    log_fitness = (1.0 - (total_cost / total_bwc)) if total_bwc > 0 else 0.0
    mean_fit = sum_trace_fit / total_cases

    rework_raw = pm4py.get_rework_cases_per_activity(df)
    rework_per_act = {
        str(act): int(cnt)
        for act, cnt in sorted(rework_raw.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))
        if int(cnt) > 0
    }
    act_counts = df.groupby(["case:concept:name", "concept:name"], sort=False).size()
    cases_any_rework = int(act_counts[act_counts >= 2].index.get_level_values(0).nunique())

    metrics = SnapshotMetrics(
        key=key,
        label=label,
        n_events=int(len(df)),
        n_cases=total_cases,
        n_variants=len(unique_variants),
        n_conformant_cases=n_conformant,
        conformant_pct=round(100.0 * n_conformant / total_cases, 2),
        log_fitness=round(log_fitness, 4),
        mean_trace_fitness=round(mean_fit, 4),
        cases_with_any_rework=cases_any_rework,
        rework_any_pct=round(100.0 * cases_any_rework / total_cases, 2),
        rework_activity_pairs_sum=int(sum(rework_per_act.values())),
        rework_per_activity=rework_per_act,
    )
    return metrics, variants_per_case


def run_cleaning_and_impact(
    raw_log: pd.DataFrame,
    quality: QualityIssuesReport,
    description: DatasetDescription,
    norm_net: Any,
    norm_im: Any,
    norm_fm: Any,
) -> CleaningAndImpactResult:
    cache = AlignmentCache(norm_net, norm_im, norm_fm)

    dup_ids = quality.duplicates.dropped_event_ids
    test_ids = set(quality.test_cases.case_ids)
    inc_ids = set(quality.incomplete_cases.case_ids)
    sys_accounts = description.system_accounts

    raw_ordered = reindex_log(raw_log)
    no_dups = reindex_log(raw_ordered.loc[~raw_ordered["EventID"].isin(dup_ids)])
    no_tests = reindex_log(
        raw_ordered.loc[~raw_ordered["case:concept:name"].isin(test_ids)]
    )
    cleaned_all = reindex_log(no_dups.loc[~no_dups["case:concept:name"].isin(test_ids)])
    cleaned_complete = reindex_log(
        cleaned_all.loc[~cleaned_all["case:concept:name"].isin(inc_ids)]
    )

    no_system = reindex_log(
        cleaned_complete.loc[~cleaned_complete["org:resource"].isin(sys_accounts)]
    )
    dropped_empty_cases = int(
        cleaned_complete["case:concept:name"].nunique()
        - (0 if no_system.empty else no_system["case:concept:name"].nunique())
    )

    ties_reversed = reindex_log(cleaned_complete, tie_event_id_asc=False)

    snapshots: list[SnapshotMetrics] = []
    m_raw, _ = evaluate_snapshot("raw", "1. Surowy dziennik", raw_ordered, cache)
    snapshots.append(m_raw)

    m_no_dups, _ = evaluate_snapshot(
        "no_duplicates", "2. Bez duplikatów", no_dups, cache
    )
    snapshots.append(m_no_dups)

    m_no_tests, _ = evaluate_snapshot(
        "no_test_cases_only",
        "2b. Surowy bez spraw testowych (izolowane)",
        no_tests,
        cache,
    )
    snapshots.append(m_no_tests)

    m_cleaned_all, _ = evaluate_snapshot(
        "cleaned_all",
        "3. Po czyszczeniu (bez duplikatów i testów)",
        cleaned_all,
        cache,
    )
    snapshots.append(m_cleaned_all)

    m_complete, vars_complete = evaluate_snapshot(
        "cleaned_complete",
        "4. Czysty kompletny (baza do zad. 4.3-4.4)",
        cleaned_complete,
        cache,
    )
    snapshots.append(m_complete)

    m_no_sys, _ = evaluate_snapshot(
        "complete_no_system",
        "K1. Kompletny bez kont systemowych (kontrolny)",
        no_system,
        cache,
    )
    snapshots.append(m_no_sys)

    m_ties_rev, vars_ties_rev = evaluate_snapshot(
        "complete_ties_reversed",
        "K2. Kompletny, odwrócone remisy EventID (kontrolny)",
        ties_reversed,
        cache,
    )
    snapshots.append(m_ties_rev)

    # Dokładne porównanie przypadków zmieniających wariant/zgodność po odwróceniu remisów
    changed_variant_cases = 0
    flipped_conformance_cases = 0
    flip_samples: list[dict[str, Any]] = []
    for cid in vars_complete.index:
        v_orig = vars_complete[cid]
        v_rev = vars_ties_rev[cid]
        if v_orig != v_rev:
            changed_variant_cases += 1
            c_orig = cache.get(v_orig)[0] < CONFORMANCE_COST_THRESHOLD
            c_rev = cache.get(v_rev)[0] < CONFORMANCE_COST_THRESHOLD
            if c_orig != c_rev:
                flipped_conformance_cases += 1
                if len(flip_samples) < 5:
                    flip_samples.append(
                        {
                            "case_id": str(cid),
                            "conformant_event_id_order": bool(c_orig),
                            "conformant_reversed_order": bool(c_rev),
                            "variant_event_id_order": " -> ".join(v_orig),
                            "variant_reversed_order": " -> ".join(v_rev),
                        }
                    )

    return CleaningAndImpactResult(
        cleaned_all=cleaned_all,
        cleaned_complete=cleaned_complete,
        snapshots=snapshots,
        no_system_dropped_empty_cases=dropped_empty_cases,
        ties_reversed_changed_variant_cases=changed_variant_cases,
        ties_reversed_flipped_conformance_cases=flipped_conformance_cases,
        ties_reversed_flip_samples=flip_samples,
    )


def save_cleaned_outputs(
    cleaned_all: pd.DataFrame,
    cleaned_complete: pd.DataFrame,
    description: DatasetDescription,
    out_dir: Path,
    *,
    use_full_names_xes: bool = True,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "cleaned_all_pkl": out_dir / "czysty_wszystkie.pkl",
        "cleaned_all_csv": out_dir / "czysty_wszystkie.csv",
        "cleaned_complete_pkl": out_dir / "czysty_kompletne.pkl",
        "cleaned_complete_csv": out_dir / "czysty_kompletne.csv",
        "cleaned_complete_xes": out_dir / "czysty_kompletne.xes",
    }
    cleaned_all.to_pickle(paths["cleaned_all_pkl"])
    cleaned_all.to_csv(paths["cleaned_all_csv"], index=False)
    cleaned_complete.to_pickle(paths["cleaned_complete_pkl"])
    cleaned_complete.to_csv(paths["cleaned_complete_csv"], index=False)
    export_to_xes(
        cleaned_complete,
        description,
        paths["cleaned_complete_xes"],
        use_full_names=use_full_names_xes,
    )
    return paths