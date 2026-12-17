from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.algo.filtering.dfg import dfg_filtering  # noqa: E402
from pm4py.objects.log.obj import EventLog  # noqa: E402

from discovery import is_graphviz_available  # noqa: E402


@dataclass(frozen=True)
class TransitionTimeRow:
    src: str
    tgt: str
    pair: str
    count: int
    zero_count: int
    median_s: float
    mean_s: float
    sum_s: float
    min_s: float
    p75_s: float
    p90_s: float
    p95_s: float
    max_s: float
    share_of_total_wait_pct: float
    cumulative_wait_pct: float
    mean_to_median_ratio: float | None


@dataclass(frozen=True)
class ChannelDeadlineRow:
    channel: str
    n_cases: int
    n_overdue: int
    overdue_pct: float
    median_delay_overdue_days: float | None
    mean_delay_overdue_days: float | None
    max_delay_days: float


@dataclass(frozen=True)
class TimeAnalysisResult:
    n_cases: int
    n_transitions_total: int
    n_unique_pairs: int
    total_wait_days: float
    wait_buckets_pct: dict[str, float]
    transitions: list[TransitionTimeRow]
    top_wait_share_top5_pct: float
    median_vs_mean_diagnosis_pl: str
    deadline_overall_cases: int
    deadline_overall_overdue: int
    deadline_overall_overdue_pct: float
    deadline_overall_median_overdue_days: float | None
    deadline_overall_mean_overdue_days: float | None
    deadline_overall_max_delay_days: float
    deadline_by_channel: list[ChannelDeadlineRow]
    overdue_samples: list[dict[str, Any]]
    performance_dfg_files: list[str]
    warnings: tuple[str, ...]


def format_duration_human(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.1f} min"
    if seconds < 86400.0:
        return f"{seconds / 3600.0:.2f} h"
    return f"{seconds / 86400.0:.2f} d"


def _prepare_ordered_df(df: pd.DataFrame) -> pd.DataFrame:
    ordered = df.copy()
    ordered["time:timestamp"] = pd.to_datetime(ordered["time:timestamp"], utc=True)
    if "case:deadline" in ordered.columns:
        ordered["case:deadline"] = pd.to_datetime(ordered["case:deadline"], utc=True)
    return ordered.sort_values(
        ["case:concept:name", "time:timestamp", "EventID"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)


def compute_transition_times(df: pd.DataFrame) -> tuple[list[TransitionTimeRow], dict[str, float], float, int]:
    ordered = _prepare_ordered_df(df)
    grp = ordered.groupby("case:concept:name", sort=False)
    ordered["_next_act"] = grp["concept:name"].shift(-1)
    ordered["_next_ts"] = grp["time:timestamp"].shift(-1)
    edges = ordered.dropna(subset=["_next_act", "_next_ts"]).copy()

    if edges.empty:
        return [], {}, 0.0, 0

    edges["delta_s"] = (edges["_next_ts"] - edges["time:timestamp"]).dt.total_seconds()
    deltas_all = edges["delta_s"].to_numpy(dtype=float)
    n_total = len(deltas_all)
    grand_sum_s = float(np.sum(deltas_all))

    buckets = {
        "0 s (ta sama sekunda)": round(100.0 * float(np.mean(deltas_all == 0.0)), 2),
        "(0 s, 1 min]": round(100.0 * float(np.mean((deltas_all > 0.0) & (deltas_all <= 60.0))), 2),
        "(1 min, 1 h]": round(100.0 * float(np.mean((deltas_all > 60.0) & (deltas_all <= 3600.0))), 2),
        "(1 h, 1 d]": round(100.0 * float(np.mean((deltas_all > 3600.0) & (deltas_all <= 86400.0))), 2),
        "(1 d, 7 d]": round(100.0 * float(np.mean((deltas_all > 86400.0) & (deltas_all <= 7 * 86400.0))), 2),
        "> 7 dni": round(100.0 * float(np.mean(deltas_all > 7 * 86400.0)), 2),
    }

    raw_rows: list[dict[str, Any]] = []
    for (src, tgt), sub in edges.groupby(["concept:name", "_next_act"], sort=False):
        vals = sub["delta_s"].to_numpy(dtype=float)
        med = float(np.median(vals))
        avg = float(np.mean(vals))
        sm = float(np.sum(vals))
        raw_rows.append(
            {
                "src": str(src),
                "tgt": str(tgt),
                "pair": f"{src} -> {tgt}",
                "count": int(len(vals)),
                "zero_count": int(np.sum(vals == 0.0)),
                "median_s": med,
                "mean_s": avg,
                "sum_s": sm,
                "min_s": float(np.min(vals)),
                "p75_s": float(np.quantile(vals, 0.75)),
                "p90_s": float(np.quantile(vals, 0.90)),
                "p95_s": float(np.quantile(vals, 0.95)),
                "max_s": float(np.max(vals)),
                "mean_to_median_ratio": round(avg / med, 2) if med > 0.0 else None,
            }
        )

    raw_rows.sort(key=lambda r: (-r["sum_s"], -r["count"], r["pair"]))

    rows: list[TransitionTimeRow] = []
    cum = 0.0
    for r in raw_rows:
        share = (100.0 * r["sum_s"] / grand_sum_s) if grand_sum_s > 0 else 0.0
        cum += share
        rows.append(
            TransitionTimeRow(
                src=r["src"],
                tgt=r["tgt"],
                pair=r["pair"],
                count=r["count"],
                zero_count=r["zero_count"],
                median_s=round(r["median_s"], 2),
                mean_s=round(r["mean_s"], 2),
                sum_s=round(r["sum_s"], 2),
                min_s=round(r["min_s"], 2),
                p75_s=round(r["p75_s"], 2),
                p90_s=round(r["p90_s"], 2),
                p95_s=round(r["p95_s"], 2),
                max_s=round(r["max_s"], 2),
                share_of_total_wait_pct=round(share, 2),
                cumulative_wait_pct=round(cum, 2),
                mean_to_median_ratio=r["mean_to_median_ratio"],
            )
        )

    return rows, buckets, grand_sum_s / 86400.0, n_total


def _build_skewness_diagnosis(
    rows: list[TransitionTimeRow], buckets: dict[str, float]
) -> str:
    if not rows:
        return "Brak przejść do analizy czasów oczekiwania."

    top = rows[0]
    fast_pct = (
        buckets.get("0 s (ta sama sekunda)", 0.0)
        + buckets.get("(0 s, 1 min]", 0.0)
        + buckets.get("(1 min, 1 h]", 0.0)
    )
    slow_pct = buckets.get("> 7 dni", 0.0)
    ratio_str = (
        f"{top.mean_to_median_ratio:.1f}×"
        if top.mean_to_median_ratio is not None
        else "∞ (mediana wynosi 0 s)"
    )
    return (
        f"Rozkład czasów oczekiwania jest skrajnie prawoskośny: {fast_pct:.1f}% wszystkich przejść "
        f"trwa ≤ 1 h (w tym {buckets.get('0 s (ta sama sekunda)', 0.0):.1f}% w tej samej sekundzie), "
        f"natomiast {slow_pct:.1f}% trwa ponad 7 dni. "
        f"Na najbardziej czasochłonnym przejściu {top.pair} ({top.share_of_total_wait_pct:.1f}% łącznego czasu) "
        f"mediana wynosi {format_duration_human(top.median_s)}, a średnia {format_duration_human(top.mean_s)} "
        f"(stosunek średnia/mediana = {ratio_str}; P90={format_duration_human(top.p90_s)}, "
        f"max={format_duration_human(top.max_s)}). "
        f"Kilka procent spraw oczekujących tygodniami (np. na odpowiedź wnioskodawcy, opinię lub dokument) "
        f"ciągnie średnią w górę, podczas gdy typowa sprawa (mediana) przechodzi ten krok znacznie szybciej."
    )


def compute_deadline_stats(
    df: pd.DataFrame,
) -> tuple[int, int, float, float | None, float | None, float, list[ChannelDeadlineRow], list[dict[str, Any]]]:
    ordered = _prepare_ordered_df(df)
    if ordered.empty:
        return 0, 0, 0.0, None, None, 0.0, [], []

    last_rows = ordered.groupby("case:concept:name", sort=False).tail(1).copy()
    last_rows["delay_days"] = (
        last_rows["time:timestamp"] - last_rows["case:deadline"]
    ).dt.total_seconds() / 86400.0
    last_rows["is_overdue"] = last_rows["time:timestamp"] > last_rows["case:deadline"]

    n_cases = int(len(last_rows))
    overdue_df = last_rows.loc[last_rows["is_overdue"]]
    n_overdue = int(len(overdue_df))
    overdue_pct = round(100.0 * n_overdue / n_cases, 2) if n_cases > 0 else 0.0
    med_ov = round(float(overdue_df["delay_days"].median()), 2) if n_overdue > 0 else None
    mean_ov = round(float(overdue_df["delay_days"].mean()), 2) if n_overdue > 0 else None
    max_delay = round(float(last_rows["delay_days"].max()), 2)

    by_channel: list[ChannelDeadlineRow] = []
    for ch, grp in last_rows.groupby("case:channel", sort=False):
        ch_n = int(len(grp))
        ch_ov_df = grp.loc[grp["is_overdue"]]
        ch_ov = int(len(ch_ov_df))
        by_channel.append(
            ChannelDeadlineRow(
                channel=str(ch),
                n_cases=ch_n,
                n_overdue=ch_ov,
                overdue_pct=round(100.0 * ch_ov / ch_n, 2) if ch_n > 0 else 0.0,
                median_delay_overdue_days=round(float(ch_ov_df["delay_days"].median()), 2)
                if ch_ov > 0
                else None,
                mean_delay_overdue_days=round(float(ch_ov_df["delay_days"].mean()), 2)
                if ch_ov > 0
                else None,
                max_delay_days=round(float(grp["delay_days"].max()), 2),
            )
        )
    by_channel.sort(key=lambda r: (-r.overdue_pct, -r.n_cases, r.channel))

    samples: list[dict[str, Any]] = []
    for _, row in overdue_df.sort_values("delay_days", ascending=False).head(5).iterrows():
        samples.append(
            {
                "case_id": str(row["case:concept:name"]),
                "channel": str(row["case:channel"]),
                "last_activity": str(row["concept:name"]),
                "last_timestamp": row["time:timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                "deadline": row["case:deadline"].strftime("%Y-%m-%d %H:%M:%S"),
                "delay_days": round(float(row["delay_days"]), 2),
            }
        )

    return n_cases, n_overdue, overdue_pct, med_ov, mean_ov, max_delay, by_channel, samples


def render_performance_dfgs(
    event_log: EventLog,
    out_dir: Path,
    *,
    paths_pct: float = 0.25,
) -> tuple[list[str], list[str]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    warnings: list[str] = []

    if not is_graphviz_available():
        warnings.append(
            "Brak programu 'dot' (Graphviz) w PATH — pominięto renderowanie PNG dla DFG z czasami."
        )
        return saved, warnings

    try:
        freq_dfg, sa_f, ea_f = pm4py.discover_dfg(event_log)
        act_cnt = pm4py.get_event_attribute_values(event_log, "concept:name")
        perf_dfg, sa_p, ea_p = pm4py.discover_performance_dfg(event_log)

        dfg_s, _, _, _ = dfg_filtering.filter_dfg_on_paths_percentage(
            dict(freq_dfg), dict(sa_f), dict(ea_f), dict(act_cnt), paths_pct
        )
        kept_edges = set(dfg_s.keys())
        perf_dfg_s = {k: v for k, v in perf_dfg.items() if k in kept_edges}
        nodes_s = {n for a, b in perf_dfg_s for n in (a, b)}
        sa_p_s = {k: v for k, v in sa_p.items() if k in nodes_s}
        ea_p_s = {k: v for k, v in ea_p.items() if k in nodes_s}

        for filename, p_obj, s_obj, e_obj, agg in [
            ("dfg_czasy_uproszczony_srednia.png", perf_dfg_s, sa_p_s, ea_p_s, "mean"),
            ("dfg_czasy_uproszczony_mediana.png", perf_dfg_s, sa_p_s, ea_p_s, "median"),
            ("dfg_czasy_pelny_srednia.png", perf_dfg, sa_p, ea_p, "mean"),
        ]:
            target = out_dir / filename
            pm4py.save_vis_performance_dfg(
                p_obj, s_obj, e_obj, str(target), aggregation_measure=agg
            )
            saved.append(str(target))
    except Exception as exc:
        warnings.append(f"Nie udało się wyrenderować DFG z czasami ({exc}).")

    return saved, warnings


def run_time_analysis(
    cleaned_complete: pd.DataFrame,
    event_log: EventLog,
    out_dir: Path | None = None,
    *,
    paths_pct: float = 0.25,
) -> TimeAnalysisResult:
    transitions, buckets, total_wait_days, n_trans_total = compute_transition_times(
        cleaned_complete
    )
    top5_share = round(sum(r.share_of_total_wait_pct for r in transitions[:5]), 2)
    diagnosis = _build_skewness_diagnosis(transitions, buckets)

    (
        dl_cases,
        dl_overdue,
        dl_pct,
        dl_med_ov,
        dl_mean_ov,
        dl_max,
        by_channel,
        overdue_samples,
    ) = compute_deadline_stats(cleaned_complete)

    perf_files: list[str] = []
    warnings: list[str] = []
    if out_dir is not None:
        perf_files, warnings = render_performance_dfgs(
            event_log, out_dir, paths_pct=paths_pct
        )

    return TimeAnalysisResult(
        n_cases=dl_cases,
        n_transitions_total=n_trans_total,
        n_unique_pairs=len(transitions),
        total_wait_days=round(total_wait_days, 2),
        wait_buckets_pct=buckets,
        transitions=transitions,
        top_wait_share_top5_pct=top5_share,
        median_vs_mean_diagnosis_pl=diagnosis,
        deadline_overall_cases=dl_cases,
        deadline_overall_overdue=dl_overdue,
        deadline_overall_overdue_pct=dl_pct,
        deadline_overall_median_overdue_days=dl_med_ov,
        deadline_overall_mean_overdue_days=dl_mean_ov,
        deadline_overall_max_delay_days=dl_max,
        deadline_by_channel=by_channel,
        overdue_samples=overdue_samples,
        performance_dfg_files=perf_files,
        warnings=tuple(warnings),
    )