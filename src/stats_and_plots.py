from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from models import DatasetDescription


def compute_summary_stats(
    log: pd.DataFrame, description: DatasetDescription
) -> dict[str, Any]:
    case_groups = log.groupby("case:concept:name", sort=False)
    case_start = case_groups["time:timestamp"].min()
    case_end = case_groups["time:timestamp"].max()
    events_per_case = case_groups.size()
    durations_hours = (case_end - case_start).dt.total_seconds() / 3600.0

    # Warianty według kolejności (time:timestamp, EventID)
    variant_series = case_groups["concept:name"].apply(tuple)
    variant_counts = variant_series.value_counts()
    total_cases = int(len(case_start))

    top_variants: list[dict[str, Any]] = []
    cumulative = 0.0
    for variant, count in variant_counts.head(10).items():
        pct = 100.0 * int(count) / total_cases
        cumulative += pct
        top_variants.append(
            {
                "variant": " -> ".join(variant),
                "cases": int(count),
                "share_pct": round(pct, 2),
                "cumulative_pct": round(cumulative, 2),
            }
        )

    # Pracownicy bez kont systemowych
    all_resources = set(log["org:resource"].unique())
    sys_accounts = description.system_accounts
    human_workers = sorted(all_resources - sys_accounts)
    seen_system_accounts = sorted(all_resources & sys_accounts)

    # Nowe sprawy w miesiącach (ciągły zakres miesięcy)
    start_months = (
        case_start.dt.tz_convert("UTC").dt.tz_localize(None).dt.strftime("%Y-%m")
    )
    month_counts_raw = start_months.value_counts().sort_index()
    min_month = pd.Timestamp(f"{month_counts_raw.index.min()}-01")
    max_month = pd.Timestamp(f"{month_counts_raw.index.max()}-01")
    full_months = pd.date_range(min_month, max_month, freq="MS").strftime("%Y-%m")
    monthly_new_cases = {
        m: int(month_counts_raw.get(m, 0)) for m in full_months
    }

    # Atrybuty spraw (jeden wiersz na sprawę)
    case_attrs = log.drop_duplicates(subset=["case:concept:name"])
    channel_counts = case_attrs["case:channel"].value_counts()
    department_counts = case_attrs["case:department"].value_counts()

    def _dist_dict(series: pd.Series) -> list[dict[str, Any]]:
        return [
            {
                "value": str(k),
                "cases": int(v),
                "share_pct": round(100.0 * int(v) / total_cases, 2),
            }
            for k, v in series.items()
        ]

    epc_freq = events_per_case.value_counts().sort_index()
    observed_activities = set(log["concept:name"].unique())
    declared_codes = {a.code for a in description.activities}

    return {
        "n_cases": total_cases,
        "n_events": int(len(log)),
        "n_activities_declared": len(declared_codes),
        "n_activities_observed": len(observed_activities),
        "unused_activities": sorted(declared_codes - observed_activities),
        "n_workers_without_system": len(human_workers),
        "system_accounts_seen": seen_system_accounts,
        "period_start_utc": log["time:timestamp"].min().strftime("%Y-%m-%d %H:%M:%S"),
        "period_end_utc": log["time:timestamp"].max().strftime("%Y-%m-%d %H:%M:%S"),
        "export_time_utc": description.export_time.strftime("%Y-%m-%d %H:%M:%S"),
        "events_per_case_summary": {
            "min": int(events_per_case.min()),
            "q1": float(events_per_case.quantile(0.25)),
            "median": float(events_per_case.median()),
            "mean": round(float(events_per_case.mean()), 2),
            "q3": float(events_per_case.quantile(0.75)),
            "p95": float(events_per_case.quantile(0.95)),
            "max": int(events_per_case.max()),
        },
        "events_per_case_freq": {str(int(k)): int(v) for k, v in epc_freq.items()},
        "duration_hours_summary": {
            "zero_duration_cases": int((durations_hours <= 0).sum()),
            "min": round(float(durations_hours.min()), 4),
            "median": round(float(durations_hours.median()), 2),
            "mean": round(float(durations_hours.mean()), 2),
            "p95": round(float(durations_hours.quantile(0.95)), 2),
            "max": round(float(durations_hours.max()), 2),
        },
        "n_variants": int(len(variant_counts)),
        "top_10_variants": top_variants,
        "monthly_new_cases": monthly_new_cases,
        "channels": _dist_dict(channel_counts),
        "departments": _dist_dict(department_counts),
    }


def _plot_duration_histogram(durations_hours: pd.Series, out_path: Path) -> None:
    zero_count = int((durations_hours <= 0).sum())
    positive = durations_hours[durations_hours > 0]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    if len(positive) > 0:
        d_min = float(positive.min())
        d_max = float(positive.max())
        if d_min == d_max:
            d_min *= 0.5
            d_max *= 2.0
        bins = np.geomspace(d_min, d_max, 35)
        ax.hist(positive, bins=bins, color="#3b6f8e", edgecolor="white", linewidth=0.6)
        ax.set_xscale("log")

        tick_candidates = [
            (1 / 60, "1 min"),
            (10 / 60, "10 min"),
            (1, "1 h"),
            (6, "6 h"),
            (24, "1 d"),
            (3 * 24, "3 d"),
            (7 * 24, "7 d"),
            (30 * 24, "30 d"),
            (90 * 24, "90 d"),
            (180 * 24, "180 d"),
            (365 * 24, "365 d"),
        ]
        ticks = [v for v, _ in tick_candidates if d_min * 0.8 <= v <= d_max * 1.2]
        labels = [lbl for v, lbl in tick_candidates if d_min * 0.8 <= v <= d_max * 1.2]
        if ticks:
            ax.set_xticks(ticks)
            ax.set_xticklabels(labels)

        median_h = float(durations_hours.median())
        if median_h > 0:
            ax.axvline(median_h, color="#c44e52", linestyle="--", linewidth=1.4, label=f"Mediana: {median_h:.1f} h")
            ax.legend(frameon=False)

    ax.set_title("Histogram czasu trwania spraw (skala logarytmiczna)")
    ax.set_xlabel("Czas trwania sprawy")
    ax.set_ylabel("Liczba spraw")
    ax.grid(axis="y", alpha=0.25)
    if zero_count > 0:
        ax.text(
            0.02,
            0.94,
            f"Pominięto sprawy z czasem trwania 0 s: {zero_count}",
            transform=ax.transAxes,
            fontsize=9,
            va="top",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f2f2f2", "edgecolor": "#cccccc"},
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_monthly_new_cases(monthly_new_cases: dict[str, int], out_path: Path) -> None:
    months = list(monthly_new_cases.keys())
    values = list(monthly_new_cases.values())

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(months, values, color="#4c7a6b", edgecolor="white", linewidth=0.5)
    ax.set_title("Liczba nowych spraw w kolejnych miesiącach")
    ax.set_xlabel("Miesiąc rozpoczęcia sprawy")
    ax.set_ylabel("Liczba spraw")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_channels_and_departments(
    channels: list[dict[str, Any]],
    departments: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))

    for ax, data, title, color in [
        (axes[0], channels, "Rozkład kanałów złożenia wniosku", "#3b6f8e"),
        (axes[1], departments, "Rozkład działów prowadzących", "#7a5b88"),
    ]:
        labels = [d["value"] for d in data][::-1]
        counts = [d["cases"] for d in data][::-1]
        pcts = [d["share_pct"] for d in data][::-1]
        bars = ax.barh(labels, counts, color=color)
        for bar, cnt, pct in zip(bars, counts, pcts):
            ax.text(
                bar.get_width() + max(counts) * 0.02,
                bar.get_y() + bar.get_height() / 2,
                f"{cnt} ({pct:.1f}%)",
                va="center",
                fontsize=8.5,
            )
        ax.set_xlim(0, max(counts) * 1.28)
        ax.set_title(title)
        ax.set_xlabel("Liczba spraw")
        ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_events_per_case(events_per_case: pd.Series, out_path: Path) -> None:
    freq = events_per_case.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.bar(freq.index.astype(int), freq.values, color="#6d8299", edgecolor="white", linewidth=0.4)
    ax.set_title("Rozkład liczby zdarzeń w sprawie")
    ax.set_xlabel("Liczba zdarzeń w sprawie")
    ax.set_ylabel("Liczba spraw")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_plots(
    log: pd.DataFrame, stats: dict[str, Any], out_dir: Path
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    case_groups = log.groupby("case:concept:name", sort=False)
    durations_hours = (
        case_groups["time:timestamp"].max() - case_groups["time:timestamp"].min()
    ).dt.total_seconds() / 3600.0
    events_per_case = case_groups.size()

    p_dur = out_dir / "czas_trwania_histogram.png"
    p_mon = out_dir / "nowe_sprawy_miesiace.png"
    p_cd = out_dir / "kanaly_i_dzialy.png"
    p_epc = out_dir / "liczba_zdarzen_w_sprawie.png"

    _plot_duration_histogram(durations_hours, p_dur)
    _plot_monthly_new_cases(stats["monthly_new_cases"], p_mon)
    _plot_channels_and_departments(stats["channels"], stats["departments"], p_cd)
    _plot_events_per_case(events_per_case, p_epc)
    return [p_dur, p_mon, p_cd, p_epc]


def format_stats_report(stats: dict[str, Any]) -> str:
    epc = stats["events_per_case_summary"]
    dur = stats["duration_hours_summary"]
    lines = [
        "=== STATYSTYKI ZADANIA 4.1 (SUROWY DZIENNIK) ===",
        f"Liczba spraw: {stats['n_cases']}",
        f"Liczba zdarzeń: {stats['n_events']}",
        f"Liczba czynności (zadeklarowane / występujące): "
        f"{stats['n_activities_declared']} / {stats['n_activities_observed']}",
        f"Liczba pracowników (bez kont systemowych): {stats['n_workers_without_system']}",
        f"Konta systemowe obecne w danych: {stats['system_accounts_seen']}",
        f"Okres (UTC): {stats['period_start_utc']} -> {stats['period_end_utc']} "
        f"(export_time: {stats['export_time_utc']})",
        f"Liczba zdarzeń w sprawie: min={epc['min']}, Q1={epc['q1']}, mediana={epc['median']}, "
        f"średnia={epc['mean']}, Q3={epc['q3']}, P95={epc['p95']}, max={epc['max']}",
        f"Czas trwania sprawy [h]: min={dur['min']}, mediana={dur['median']}, "
        f"średnia={dur['mean']}, P95={dur['p95']}, max={dur['max']} "
        f"(spraw 0 s: {dur['zero_duration_cases']})",
        f"Liczba wariantów: {stats['n_variants']}",
        "",
        "Top 10 wariantów:",
    ]
    for idx, v in enumerate(stats["top_10_variants"], start=1):
        lines.append(
            f"  {idx:2d}. {v['cases']:4d} ({v['share_pct']:5.2f}%, "
            f"skum. {v['cumulative_pct']:6.2f}%): {v['variant']}"
        )

    lines.append("\nNowe sprawy w miesiącach:")
    for month, count in stats["monthly_new_cases"].items():
        lines.append(f"  {month}: {count}")

    lines.append("\nRozkład kanałów:")
    for row in stats["channels"]:
        lines.append(f"  {row['value']}: {row['cases']} ({row['share_pct']:.2f}%)")

    lines.append("\nRozkład działów:")
    for row in stats["departments"]:
        lines.append(f"  {row['value']}: {row['cases']} ({row['share_pct']:.2f}%)")

    return "\n".join(lines) + "\n"


def save_stats_files(stats: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "statystyki_4_1.json"
    txt_path = out_dir / "statystyki_4_1.txt"
    json_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    txt_path.write_text(format_stats_report(stats), encoding="utf-8")
    return txt_path, json_path