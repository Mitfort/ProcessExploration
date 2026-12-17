from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from conformance import ConformanceResult
from time_analysis import TimeAnalysisResult, format_duration_human


def format_segment4_report(
    conf: ConformanceResult,
    time_res: TimeAnalysisResult,
) -> str:
    cmp = conf.comparison
    lines: list[str] = ["=== RAPORT ZGODNOŚCI I CZASÓW (ZADANIE 4.4) ==="]

    # 1. Porównanie alignments vs TBR
    lines.append("\n[1] Zgodność z modelem normatywnym: dopasowania (alignments) vs odtwarzanie znaczników (TBR)")
    lines.append(
        f"  Liczba spraw kompletnych: {conf.n_cases}\n"
        f"  Alignments: zgodnych {cmp.align_conformant_cases} ({cmp.align_conformant_pct:.2f}%), "
        f"fitness dziennika = {cmp.align_log_fitness:.4f} (średni ślad = {cmp.align_mean_trace_fitness:.4f}), "
        f"precyzja = {cmp.align_precision} ({cmp.align_precision_method})\n"
        f"  Token-based replay: zgodnych {cmp.tbr_fit_cases} ({cmp.tbr_fit_pct:.2f}%), "
        f"fitness dziennika = {cmp.tbr_log_fitness:.4f} (średni ślad = {cmp.tbr_mean_trace_fitness:.4f}), "
        f"brakujące żetony = {cmp.total_missing_tokens}, pozostałe żetony = {cmp.total_remaining_tokens}"
    )
    lines.append(
        f"  Zgodność obu metod (liczba spraw): obie=zgodne {cmp.both_fit_cases}, "
        f"obie=niezgodne {cmp.both_unfit_cases}, "
        f"tylko alignments=zgodne {cmp.align_fit_tbr_unfit_cases}, "
        f"tylko TBR=zgodne {cmp.align_unfit_tbr_fit_cases}"
    )
    if cmp.discordant_samples:
        lines.append("  Przykłady rozbieżności między alignments a TBR:")
        for s in cmp.discordant_samples:
            lines.append(
                f"    {s['case_id']}: align={s['align_conformant']}, tbr={s['tbr_is_fit']} "
                f"(m={s['missing_tokens']}, r={s['remaining_tokens']}) | odchylenia: {s['deviations']}"
            )
    for note in cmp.notes:
        lines.append(f"  UWAGA: {note}")

    # 2. Pojedyncze ruchy +x i -x
    lines.append("\n[2] Najczęstsze ruchy tylko w dzienniku (+x, zbędne / w złym miejscu)")
    if conf.top_log_only_moves:
        for mv in conf.top_log_only_moves[:10]:
            lines.append(
                f"  {mv.move:<8} sprawy={mv.n_cases:4d} ({mv.share_of_cases_pct:5.2f}%), "
                f"wystąpienia={mv.total_occurrences:4d} — {mv.description_pl}"
            )
    else:
        lines.append("  Brak ruchów tylko w dzienniku.")

    lines.append("\n[3] Najczęstsze ruchy tylko w modelu (-x, brakujące / pominięte)")
    if conf.top_model_only_moves:
        for mv in conf.top_model_only_moves[:10]:
            lines.append(
                f"  {mv.move:<8} sprawy={mv.n_cases:4d} ({mv.share_of_cases_pct:5.2f}%), "
                f"wystąpienia={mv.total_occurrences:4d} — {mv.description_pl}"
            )
    else:
        lines.append("  Brak ruchów tylko w modelu.")

    # 3. Niejednoznaczności zamiany kolejności
    sw = conf.swap_summary
    lines.append("\n[4] Zamiany kolejności (+x razem z -x w jednej sprawie)")
    lines.append(
        f"  Sprawy z parą (+x, -x): {sw.n_cases_with_swaps} "
        f"({sw.share_of_nonconformant_pct:.2f}% spraw niezgodnych)"
    )
    if sw.by_activity_cases:
        lines.append(
            "  Czynności z parą (+x, -x): "
            + ", ".join(f"{act}: {cnt}" for act, cnt in sw.by_activity_cases.items())
        )
        lines.append(
            "  Uwaga: dopasowanie o minimalnym koszcie nie zawsze jest jedyne — np. +T04 -T04 i +T05 -T05 "
            "mają ten sam koszt i opisują jedną zamianę kolejności (powtarzalność zapewnia PYTHONHASHSEED=0)."
        )

    # 4. Najczęstsze zestawy odchyleń + przykładowe sprawy dla top 3
    lines.append("\n[5] Najczęstsze zestawy odchyleń (top 10; dla top 3 szczegółowe wyjaśnienie i przykład)")
    if conf.deviation_sets:
        for idx, ds in enumerate(conf.deviation_sets[:10], start=1):
            swap_tag = " [zamiana kolejności]" if ds.has_swap_ambiguity else ""
            lines.append(
                f"  {idx:2d}. {ds.deviation_set_str:<30} {ds.n_cases:4d} spraw "
                f"({ds.share_of_cases_pct:5.2f}% wszystkich, {ds.share_of_nonconformant_pct:5.2f}% niezgodnych){swap_tag}"
            )
            if idx <= 3:
                lines.append(f"      Znaczenie : {ds.explanation_pl}")
                lines.append(
                    f"      Przykład  : {ds.sample_case_id} "
                    f"(inne: {', '.join(ds.sample_case_ids)})"
                )
                lines.append(f"      Wariant   : {ds.sample_variant}")
    else:
        lines.append("  Brak spraw niezgodnych z modelem normatywnym.")

    # 5. Czasy przejść DFG
    lines.append("\n[6] Czasy oczekiwania między bezpośrednio następującymi po sobie czynnościami (DFG z czasami)")
    lines.append(
        f"  Łącznie przejść: {time_res.n_transitions_total}, unikalnych par: {time_res.n_unique_pairs}, "
        f"łączny czas oczekiwania: {time_res.total_wait_days:.2f} dni, "
        f"udział top 5 przejść: {time_res.top_wait_share_top5_pct:.2f}%"
    )
    if time_res.wait_buckets_pct:
        lines.append(
            "  Rozkład odstępów: "
            + ", ".join(f"{k}: {v:.1f}%" for k, v in time_res.wait_buckets_pct.items())
        )
    header = (
        f"  {'Przejście':<18} {'Liczba':>6} {'Mediana':>10} {'Średnia':>10} "
        f"{'P90':>10} {'Suma [d]':>10} {'Udział':>7} {'Skum.':>7} {'Śr/Med':>8}"
    )
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for r in time_res.transitions[:15]:
        ratio_txt = f"{r.mean_to_median_ratio:7.1f}x" if r.mean_to_median_ratio is not None else "  inf(0)"
        lines.append(
            f"  {r.pair:<18} {r.count:6d} {format_duration_human(r.median_s):>10} "
            f"{format_duration_human(r.mean_s):>10} {format_duration_human(r.p90_s):>10} "
            f"{r.sum_s / 86400.0:10.1f} {r.share_of_total_wait_pct:6.2f}% "
            f"{r.cumulative_wait_pct:6.2f}% {ratio_txt:>8}"
        )
    lines.append(f"\n  Diagnoza (dlaczego mediana != średnia): {time_res.median_vs_mean_diagnosis_pl}")

    for w in time_res.warnings:
        lines.append(f"  UWAGA: {w}")

    # 6. Terminowość (Deadline)
    lines.append("\n[7] Terminowość zakończenia spraw (ostatnie zdarzenie > Deadline)")
    ov_med = (
        f"{time_res.deadline_overall_median_overdue_days:.2f} d"
        if time_res.deadline_overall_median_overdue_days is not None
        else "n/d"
    )
    ov_mean = (
        f"{time_res.deadline_overall_mean_overdue_days:.2f} d"
        if time_res.deadline_overall_mean_overdue_days is not None
        else "n/d"
    )
    lines.append(
        f"  Ogółem: {time_res.deadline_overall_overdue} / {time_res.deadline_overall_cases} "
        f"spraw po terminie ({time_res.deadline_overall_overdue_pct:.2f}%), "
        f"mediana spóźnienia={ov_med}, średnia spóźnienia={ov_mean}, "
        f"max opóźnienie={time_res.deadline_overall_max_delay_days:.2f} d"
    )
    dl_header = f"  {'Kanał':<18} {'Po term.':>8} {'Sprawy':>7} {'Odsetek':>8} {'Med. opóźn.':>12} {'Śr. opóźn.':>11}"
    lines.append(dl_header)
    lines.append("  " + "-" * (len(dl_header) - 2))
    for row in time_res.deadline_by_channel:
        m_txt = f"{row.median_delay_overdue_days:.2f} d" if row.median_delay_overdue_days is not None else "n/d"
        a_txt = f"{row.mean_delay_overdue_days:.2f} d" if row.mean_delay_overdue_days is not None else "n/d"
        lines.append(
            f"  {row.channel:<18} {row.n_overdue:8d} {row.n_cases:7d} {row.overdue_pct:7.2f}% "
            f"{m_txt:>12} {a_txt:>11}"
        )

    if time_res.overdue_samples:
        lines.append("  Przykłady spraw z największym przekroczeniem terminu:")
        for s in time_res.overdue_samples:
            lines.append(
                f"    {s['case_id']} ({s['channel']}): koniec={s['last_timestamp']} ({s['last_activity']}), "
                f"deadline={s['deadline']}, spóźnienie={s['delay_days']:.2f} d"
            )

    return "\n".join(lines) + "\n"


def save_segment4_artifacts(
    conf: ConformanceResult,
    time_res: TimeAnalysisResult,
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "raport_zgodnosc_czasy_4_4.txt"
    json_path = out_dir / "zgodnosc_czasy_4_4.json"
    dev_csv = out_dir / "zestawy_odchylen_4_4.csv"
    moves_csv = out_dir / "ruchy_odchylen_4_4.csv"
    cases_csv = out_dir / "zgodnosc_sprawy_4_4.csv"
    times_csv = out_dir / "czasy_przejsc_dfg_4_4.csv"
    dl_csv = out_dir / "terminowosc_kanaly_4_4.csv"

    txt_path.write_text(format_segment4_report(conf, time_res), encoding="utf-8")

    payload = {
        "conformance": {
            "n_cases": conf.n_cases,
            "comparison": asdict(conf.comparison),
            "top_log_only_moves": [asdict(m) for m in conf.top_log_only_moves],
            "top_model_only_moves": [asdict(m) for m in conf.top_model_only_moves],
            "swap_summary": asdict(conf.swap_summary),
            "deviation_sets": [asdict(d) for d in conf.deviation_sets],
        },
        "time_analysis": asdict(time_res),
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with dev_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "deviation_set",
                "n_cases",
                "share_of_cases_pct",
                "share_of_nonconformant_pct",
                "has_swap_ambiguity",
                "swap_activities",
                "sample_case_id",
                "sample_variant",
                "explanation_pl",
            ]
        )
        for d in conf.deviation_sets:
            w.writerow(
                [
                    d.deviation_set_str,
                    d.n_cases,
                    d.share_of_cases_pct,
                    d.share_of_nonconformant_pct,
                    d.has_swap_ambiguity,
                    " ".join(d.swap_activities),
                    d.sample_case_id,
                    d.sample_variant,
                    d.explanation_pl,
                ]
            )

    with moves_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["move", "activity", "move_type", "n_cases", "share_of_cases_pct", "total_occurrences", "description_pl"])
        for mv in [*conf.top_model_only_moves, *conf.top_log_only_moves]:
            w.writerow(
                [
                    mv.move,
                    mv.activity,
                    mv.move_type,
                    mv.n_cases,
                    mv.share_of_cases_pct,
                    mv.total_occurrences,
                    mv.description_pl,
                ]
            )

    with cases_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "case_id",
                "align_conformant",
                "align_cost",
                "align_fitness",
                "deviation_set",
                "swap_activities",
                "tbr_is_fit",
                "tbr_fitness",
                "tbr_missing_tokens",
                "tbr_remaining_tokens",
                "variant",
            ]
        )
        for r in conf.case_records:
            w.writerow(
                [
                    r.case_id,
                    r.align_conformant,
                    r.align_cost,
                    r.align_fitness,
                    r.deviation_set_str,
                    " ".join(r.swap_activities),
                    r.tbr_is_fit,
                    r.tbr_fitness,
                    r.tbr_missing_tokens,
                    r.tbr_remaining_tokens,
                    r.variant,
                ]
            )

    with times_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "src",
                "tgt",
                "pair",
                "count",
                "zero_count",
                "median_s",
                "mean_s",
                "p75_s",
                "p90_s",
                "p95_s",
                "max_s",
                "sum_s",
                "sum_days",
                "share_of_total_wait_pct",
                "cumulative_wait_pct",
                "mean_to_median_ratio",
            ]
        )
        for r in time_res.transitions:
            w.writerow(
                [
                    r.src,
                    r.tgt,
                    r.pair,
                    r.count,
                    r.zero_count,
                    r.median_s,
                    r.mean_s,
                    r.p75_s,
                    r.p90_s,
                    r.p95_s,
                    r.max_s,
                    r.sum_s,
                    round(r.sum_s / 86400.0, 2),
                    r.share_of_total_wait_pct,
                    r.cumulative_wait_pct,
                    r.mean_to_median_ratio,
                ]
            )

    with dl_csv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "channel",
                "n_overdue",
                "n_cases",
                "overdue_pct",
                "median_delay_overdue_days",
                "mean_delay_overdue_days",
                "max_delay_days",
            ]
        )
        w.writerow(
            [
                "OGÓŁEM",
                time_res.deadline_overall_overdue,
                time_res.deadline_overall_cases,
                time_res.deadline_overall_overdue_pct,
                time_res.deadline_overall_median_overdue_days,
                time_res.deadline_overall_mean_overdue_days,
                time_res.deadline_overall_max_delay_days,
            ]
        )
        for row in time_res.deadline_by_channel:
            w.writerow(
                [
                    row.channel,
                    row.n_overdue,
                    row.n_cases,
                    row.overdue_pct,
                    row.median_delay_overdue_days,
                    row.mean_delay_overdue_days,
                    row.max_delay_days,
                ]
            )

    return {
        "txt": txt_path,
        "json": json_path,
        "deviation_sets_csv": dev_csv,
        "moves_csv": moves_csv,
        "cases_csv": cases_csv,
        "times_csv": times_csv,
        "deadlines_csv": dl_csv,
    }


def _plot_deviations(conf: ConformanceResult, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    top_sets = conf.deviation_sets[:10][::-1]
    ax0 = axes[0]
    if top_sets:
        labels = [d.deviation_set_str for d in top_sets]
        vals = [d.n_cases for d in top_sets]
        bars = ax0.barh(labels, vals, color="#b85d43")
        xmax = max(vals)
        for bar, v in zip(bars, vals):
            ax0.text(v + xmax * 0.02, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=8.5)
        ax0.set_xlim(0, xmax * 1.18)
        ax0.set_xlabel("Liczba spraw")
        ax0.grid(axis="x", alpha=0.25)
    else:
        ax0.text(0.5, 0.5, "Brak odchyleń", ha="center", va="center")
    ax0.set_title("Top 10 zestawów odchyleń")

    combined_moves = sorted(
        [*conf.top_model_only_moves[:6], *conf.top_log_only_moves[:6]],
        key=lambda m: (m.n_cases, m.move),
    )[-12:]
    ax1 = axes[1]
    if combined_moves:
        m_labels = [m.move for m in combined_moves]
        m_vals = [m.n_cases for m in combined_moves]
        m_colors = ["#3b6f8e" if m.move_type == "model_only" else "#c44e52" for m in combined_moves]
        bars = ax1.barh(m_labels, m_vals, color=m_colors)
        xmax = max(m_vals)
        for bar, v in zip(bars, m_vals):
            ax1.text(v + xmax * 0.02, bar.get_y() + bar.get_height() / 2, str(v), va="center", fontsize=8.5)
        ax1.set_xlim(0, xmax * 1.18)
        ax1.set_xlabel("Liczba spraw z ruchem")
        ax1.grid(axis="x", alpha=0.25)
        from matplotlib.patches import Patch

        ax1.legend(
            handles=[
                Patch(color="#3b6f8e", label="Tylko w modelu (-x)"),
                Patch(color="#c44e52", label="Tylko w dzienniku (+x)"),
            ],
            frameon=False,
            loc="lower right",
            fontsize=8.5,
        )
    else:
        ax1.text(0.5, 0.5, "Brak pojedynczych ruchów", ha="center", va="center")
    ax1.set_title("Najczęstsze ruchy niesynchroniczne")

    fig.suptitle("Analiza odchyleń od modelu normatywnego (alignments)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_waiting_times(time_res: TimeAnalysisResult, out_path: Path) -> None:
    top_rows = time_res.transitions[:12][::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)

    if not top_rows:
        axes[0].text(0.5, 0.5, "Brak przejść", ha="center", va="center")
        fig.tight_layout()
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    labels = [r.pair for r in top_rows]
    sum_days = [r.sum_s / 86400.0 for r in top_rows]
    shares = [r.share_of_total_wait_pct for r in top_rows]
    y = np.arange(len(top_rows))

    bars = axes[0].barh(y, sum_days, color="#4c7a6b")
    xmax = max(sum_days) if sum_days else 1.0
    for bar, d_val, pct in zip(bars, sum_days, shares):
        axes[0].text(
            d_val + xmax * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{d_val:.0f} d ({pct:.1f}%)",
            va="center",
            fontsize=8,
        )
    axes[0].set_xlim(0, xmax * 1.28)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.5)
    axes[0].set_xlabel("Łączny czas oczekiwania [dni]")
    axes[0].set_title("Top 12 przejść wg łącznego czasu oczekiwania")
    axes[0].grid(axis="x", alpha=0.25)

    floor_h = 1.0 / 3600.0  # 1 s jako próg wyświetlania na osi logarytmicznej
    med_h_raw = [r.median_s / 3600.0 for r in top_rows]
    mean_h_raw = [r.mean_s / 3600.0 for r in top_rows]
    med_h_plot = [max(v, floor_h) for v in med_h_raw]
    mean_h_plot = [max(v, floor_h) for v in mean_h_raw]

    h = 0.36
    axes[1].barh(y - h / 2, med_h_plot, height=h, color="#3b6f8e", label="Mediana")
    axes[1].barh(y + h / 2, mean_h_plot, height=h, color="#c44e52", label="Średnia")
    axes[1].set_xscale("log")
    for idx, (m_raw, a_raw) in enumerate(zip(med_h_raw, mean_h_raw)):
        if m_raw == 0.0:
            axes[1].text(floor_h * 1.25, y[idx] - h / 2, "0 s", va="center", fontsize=7.5, color="#3b6f8e")
        if a_raw == 0.0:
            axes[1].text(floor_h * 1.25, y[idx] + h / 2, "0 s", va="center", fontsize=7.5, color="#c44e52")
    axes[1].set_xlabel("Czas oczekiwania [h] (skala logarytmiczna)")
    axes[1].set_title("Mediana vs średnia (efekt długiego ogona)")
    axes[1].grid(axis="x", alpha=0.25)
    axes[1].legend(frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_deadlines(time_res: TimeAnalysisResult, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    rows = time_res.deadline_by_channel
    if rows:
        labels = [r.channel for r in rows]
        pcts = [r.overdue_pct for r in rows]
        bars = ax.bar(labels, pcts, color="#7a5b88", edgecolor="white", linewidth=0.6)
        ymax = max(max(pcts), time_res.deadline_overall_overdue_pct, 1.0)
        for bar, r in zip(bars, rows):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                r.overdue_pct + ymax * 0.025,
                f"{r.overdue_pct:.1f}%\n({r.n_overdue}/{r.n_cases})",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )
        ax.axhline(
            time_res.deadline_overall_overdue_pct,
            color="#c44e52",
            linestyle="--",
            linewidth=1.5,
            label=f"Ogółem: {time_res.deadline_overall_overdue_pct:.1f}%",
        )
        ax.set_ylim(0, ymax * 1.25)
        ax.set_ylabel("Odsetek spraw po terminie [%]")
        ax.set_xlabel("Kanał złożenia wniosku")
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "Brak danych o terminach", ha="center", va="center")

    ax.set_title("Sprawy zakończone po terminie (Deadline) według kanału")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_segment4_plots(
    conf: ConformanceResult,
    time_res: TimeAnalysisResult,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "odchylenia_top_4_4.png"
    p2 = out_dir / "czasy_oczekiwania_top_4_4.png"
    p3 = out_dir / "terminowosc_kanaly_4_4.png"

    _plot_deviations(conf, p1)
    _plot_waiting_times(time_res, p2)
    _plot_deadlines(time_res, p3)
    return [p1, p2, p3]