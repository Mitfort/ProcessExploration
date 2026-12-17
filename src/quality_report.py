from __future__ import annotations

import csv
from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cleaning_and_impact import CleaningAndImpactResult, SnapshotMetrics
from quality_checks import QualityIssuesReport


def _snap_map(impact: CleaningAndImpactResult) -> dict[str, SnapshotMetrics]:
    return {s.key: s for s in impact.snapshots}


def build_decisions(
    quality: QualityIssuesReport, impact: CleaningAndImpactResult
) -> list[dict[str, str]]:
    snaps = _snap_map(impact)
    raw = snaps["raw"]
    no_dup = snaps["no_duplicates"]
    no_test = snaps["no_test_cases_only"]
    cleaned_all = snaps["cleaned_all"]
    complete = snaps["cleaned_complete"]
    no_sys = snaps["complete_no_system"]
    ties_rev = snaps["complete_ties_reversed"]

    dup = quality.duplicates
    if dup.n_excess_rows > 0:
        dates = ", ".join(f"{d} ({c})" for d, c in dup.by_date_utc.items())
        dup_decision = "USUNĄĆ"
        dup_reason = (
            f"Znaleziono {dup.n_excess_rows} nadmiarowych kopii zdarzeń z dni: {dates}. "
            f"To techniczne duble (identyczna sprawa, czynność, czas, wykonawca i grupa), "
            f"które sztucznie zawyżają powtórzenia czynności (sprawy z reworkiem: "
            f"{raw.cases_with_any_rework} -> {no_dup.cases_with_any_rework}, "
            f"pary czynność-sprawa: {raw.rework_activity_pairs_sum} -> {no_dup.rework_activity_pairs_sum}) "
            f"oraz liczbę wariantów ({raw.n_variants} -> {no_dup.n_variants})."
        )
    else:
        dup_decision = "BRAK PROBLEMU (zostawić)"
        dup_reason = "Nie wykryto zdublowanych zdarzeń."

    tc = quality.test_cases
    if tc.n_cases > 0:
        accs = ", ".join(f"{k} ({v})" for k, v in tc.accounts_used.items())
        test_decision = "USUNĄĆ"
        test_reason = (
            f"Wykryto {tc.n_cases} spraw wykonanych w całości przez konta testowe: {accs} "
            f"({tc.n_events_raw} zdarzeń w surowym dzienniku, {tc.n_events_after_dedup} po deduplikacji). "
            f"Nie odzwierciedlają rzeczywistej pracy urzędu; bez nich względem surowego: "
            f"warianty {raw.n_variants} -> {no_test.n_variants}, "
            f"zgodność {raw.conformant_pct:.2f}% -> {no_test.conformant_pct:.2f}%."
        )
    else:
        test_decision = "BRAK PROBLEMU (zostawić)"
        test_reason = "Nie wykryto spraw wykonanych w całości przez konta testowe."

    inc = quality.incomplete_cases
    inc_decision = "WYKLUCZYĆ z zad. 4.3–4.4 (zostawić w archiwum)"
    inc_reason = (
        f"Wykryto {inc.n_cases} spraw niekompletnych ({inc.share_of_cleaned_cases_pct:.2f}% spraw po czyszczeniu). "
        f"W ciągu ostatnich 60 dni przed eksportem rozpoczęło się {inc.started_within_60d} z nich "
        f"(ostatnie 30 dni: {inc.started_within_30d}), więc mieszają sprawy wciąż otwarte z przerwanymi. "
        f"Wykluczenie ich ze zbioru do odkrywania i sprawdzania zgodności zmienia liczbę wariantów "
        f"({cleaned_all.n_variants} -> {complete.n_variants}) i odsetek zgodnych spraw "
        f"({cleaned_all.conformant_pct:.2f}% -> {complete.conformant_pct:.2f}%)."
    )

    sa = quality.system_accounts
    sys_decision = "ZOSTAWIĆ w dzienniku (wykluczać w analizie pracowników)"
    sys_reason = (
        f"Konta systemowe odpowiadają za {sa.total_events} zdarzeń ({sa.share_of_events_pct:.2f}% dziennika). "
        f"Są częścią realnego procesu (np. automatyczna rejestracja/wysyłka): ich usunięcie "
        f"zmienia zgodność z modelem normatywnym ({complete.conformant_pct:.2f}% -> {no_sys.conformant_pct:.2f}%, "
        f"fitness {complete.log_fitness:.4f} -> {no_sys.log_fitness:.4f}) i usuwa "
        f"{impact.no_system_dropped_empty_cases} pustych spraw. W zadaniach organizacyjnych (6.1–8.1) "
        f"należy je jednak pomijać przy zliczaniu pracowników i wyznaczaniu prowadzącego."
    )

    ties = quality.timestamp_ties_cleaned_all
    ties_decision = "ZOSTAWIĆ i sortować deterministycznie po EventID"
    ties_reason = (
        f"Po deduplikacji pozostaje {ties.n_tie_groups} grup zdarzeń z tym samym znacznikiem czasu "
        f"({ties.n_cases_with_ties} spraw, {ties.share_of_cases_pct:.2f}% spraw), ponieważ czas zapisano "
        f"z dokładnością do sekundy. Odwrócenie kolejności EventID w remisach zmienia wariant w "
        f"{impact.ties_reversed_changed_variant_cases} sprawach i odwraca ocenę zgodności w "
        f"{impact.ties_reversed_flipped_conformance_cases} sprawach "
        f"({complete.conformant_pct:.2f}% -> {ties_rev.conformant_pct:.2f}%), "
        f"ale nie wpływa na liczbę powtórzeń czynności ({complete.cases_with_any_rework}). "
        f"Zostawiamy zdarzenia, stosując rosnące EventID jako regułę rozstrzygania remisów."
    )

    return [
        {"problem": "Zdublowane zdarzenia", "decyzja": dup_decision, "uzasadnienie": dup_reason},
        {"problem": "Sprawy kont testowych", "decyzja": test_decision, "uzasadnienie": test_reason},
        {"problem": "Sprawy niekompletne", "decyzja": inc_decision, "uzasadnienie": inc_reason},
        {"problem": "Konta systemowe", "decyzja": sys_decision, "uzasadnienie": sys_reason},
        {"problem": "Remisy znaczników czasu", "decyzja": ties_decision, "uzasadnienie": ties_reason},
    ]


def format_quality_report(
    quality: QualityIssuesReport,
    impact: CleaningAndImpactResult,
    decisions: list[dict[str, str]],
) -> str:
    lines: list[str] = ["=== RAPORT JAKOŚCI DANYCH (ZADANIE 4.2) ==="]

    # 1. Duplikaty
    dup = quality.duplicates
    lines.append("\n[1] Zdublowane zdarzenia (identyczne CaseID, Activity, Timestamp, Resource, Group)")
    lines.append(
        f"  Nadmiarowe zdarzenia do usunięcia: {dup.n_excess_rows} "
        f"(wiersze w grupach z duplikatami: {dup.n_rows_in_duplicate_groups}, "
        f"dotknięte sprawy: {dup.n_affected_cases})"
    )
    if dup.by_date_utc:
        lines.append("  Dni powstania duplikatów (UTC): " + ", ".join(f"{d}: {c}" for d, c in dup.by_date_utc.items()))
        lines.append("  Czynności w duplikatach: " + ", ".join(f"{k}: {v}" for k, v in dup.by_activity.items()))
        lines.append("  Wykonawcy w duplikatach: " + ", ".join(f"{k}: {v}" for k, v in dup.by_resource.items()))
        if dup.event_id_gap_summary:
            g = dup.event_id_gap_summary
            lines.append(
                f"  Odstęp EventID (duplikat - oryginał): min={g['min']}, mediana={g['median']}, "
                f"średnia={g['mean']}, max={g['max']}"
            )
        lines.append("  Przykładowe duplikaty:")
        for s in dup.samples[:5]:
            lines.append(
                f"    {s['case_id']} | {s['activity']} | {s['timestamp']} | {s['resource']} | "
                f"orig={s['orig_event_id']} dup={s['dup_event_id']} (gap={s['event_id_gap']})"
            )

    # 2. Sprawy testowe
    tc = quality.test_cases
    lines.append("\n[2] Sprawy kont testowych (wszystkie zdarzenia przez konto zawierające 'test')")
    lines.append(
        f"  Liczba spraw testowych: {tc.n_cases} "
        f"(zdarzeń surowych: {tc.n_events_raw}, po deduplikacji: {tc.n_events_after_dedup})"
    )
    if tc.case_ids:
        lines.append("  ID spraw: " + ", ".join(tc.case_ids))
        lines.append("  Konta testowe: " + ", ".join(f"{k}: {v}" for k, v in tc.accounts_used.items()))
    lines.append(
        f"  Sprawy częściowo testowe (nieusuwane jako w pełni testowe): {len(tc.partial_test_case_ids)}"
    )
    for pd_item in tc.partial_test_details[:5]:
        lines.append(
            f"    {pd_item['case_id']}: {pd_item['n_test_events']}/{pd_item['n_events']} "
            f"zdarzeń testowych ({pd_item['test_accounts']} vs {pd_item['other_accounts']})"
        )

    # 3. Sprawy niekompletne
    inc = quality.incomplete_cases
    lines.append("\n[3] Sprawy niekompletne (ostatnie zdarzenie spoza end_activities)")
    lines.append(
        f"  Liczba spraw niekompletnych: {inc.n_cases} ({inc.share_of_cleaned_cases_pct:.2f}% po czyszczeniu), "
        f"zdarzeń: {inc.n_events}"
    )
    if inc.last_activity_counts:
        lines.append("  Ostatnia czynność: " + ", ".join(f"{k}: {v}" for k, v in inc.last_activity_counts.items()))
        lines.append(
            f"  Rozpoczęte <=30 dni przed eksportem: {inc.started_within_30d}, "
            f"<=60 dni: {inc.started_within_60d}; ostatnie zdarzenie <=30 dni: {inc.last_event_within_30d}"
        )
        if inc.days_start_to_export and inc.days_last_to_export:
            ds = inc.days_start_to_export
            dl = inc.days_last_to_export
            lines.append(
                f"  Dni od startu do eksportu: min={ds['min']}, Q1={ds['q1']}, "
                f"mediana={ds['median']}, Q3={ds['q3']}, max={ds['max']}"
            )
            lines.append(
                f"  Dni od ost. zdarzenia do eksportu: min={dl['min']}, Q1={dl['q1']}, "
                f"mediana={dl['median']}, Q3={dl['q3']}, max={dl['max']}"
            )
        lines.append("  Kanały: " + ", ".join(f"{k}: {v}" for k, v in inc.by_channel.items()))
        lines.append("  Działy: " + ", ".join(f"{k}: {v}" for k, v in inc.by_department.items()))
        lines.append("  Najczęstsze niekompletne warianty:")
        for v in inc.top_variants:
            lines.append(f"    {v['cases']:3d}: {v['variant']}")
        lines.append("  Rozpoczęcia w miesiącach (niekompletne / wszystkie):")
        for row in inc.monthly_breakdown:
            if row["incomplete_cases"] > 0 or row["total_cases"] > 0:
                lines.append(
                    f"    {row['month']}: {row['incomplete_cases']:3d} / {row['total_cases']:3d} "
                    f"({row['incomplete_pct']:5.1f}%)"
                )

    # 4. Konta systemowe
    sa = quality.system_accounts
    lines.append("\n[4] Konta systemowe (po usunięciu duplikatów i spraw testowych)")
    lines.append(
        f"  Łącznie zdarzeń kont systemowych: {sa.total_events} ({sa.share_of_events_pct:.2f}%), "
        f"spraw dotkniętych: {sa.n_cases_touched}"
    )
    for d in sa.details:
        acts = ", ".join(f"{k}: {v}" for k, v in list(d.activity_counts.items())[:8])
        grps = ", ".join(f"{k}: {v}" for k, v in d.group_counts.items())
        lines.append(
            f"  - {d.account}: {d.n_events} zdarzeń ({d.share_of_events_pct:.2f}%), "
            f"{d.n_cases} spraw, start={d.as_first_event_cases}, koniec={d.as_last_event_cases}, "
            f"jedyny wykonawca={d.sole_executor_cases}"
        )
        lines.append(f"      czynności: {acts}")
        lines.append(f"      grupy: {grps}")

    # 5. Remisy znaczników czasu
    lines.append("\n[5] Zdarzenia o tym samym znaczniku czasu w sprawie")
    for t in (quality.timestamp_ties_raw, quality.timestamp_ties_cleaned_all):
        lines.append(f"  [{t.label}]")
        lines.append(
            f"    Grupy remisów: {t.n_tie_groups}, zdarzeń: {t.n_events_in_ties}, "
            f"spraw: {t.n_cases_with_ties} ({t.share_of_cases_pct:.2f}%)"
        )
        lines.append(
            f"    Rodzaje: czyste duplikaty={t.n_groups_pure_duplicates}, "
            f"ta sama czynność (inne zasoby/grupa)={t.n_groups_same_activity_diff_meta}, "
            f"różne czynności={t.n_groups_with_distinct_activities}"
        )
        if t.top_activity_pairs:
            lines.append(
                "    Top pary (wg EventID): "
                + ", ".join(f"{p['pair']} ({p['count']})" for p in t.top_activity_pairs[:6])
            )
        if t.bidirectional_pairs:
            lines.append(
                "    Pary występujące w obu kolejnościach: "
                + ", ".join(
                    f"{bp['a']}/{bp['b']} ({bp['count_ab']}:{bp['count_ba']})"
                    for bp in t.bidirectional_pairs[:6]
                )
            )
    lines.append(
        f"  Wpływ odwrócenia remisów (kompletne): zmiana wariantu w "
        f"{impact.ties_reversed_changed_variant_cases} sprawach, "
        f"zmiana statusu zgodności w {impact.ties_reversed_flipped_conformance_cases} sprawach."
    )
    for sample in impact.ties_reversed_flip_samples:
        lines.append(
            f"    {sample['case_id']}: {sample['conformant_event_id_order']} -> "
            f"{sample['conformant_reversed_order']} | {sample['variant_event_id_order']} "
            f"vs {sample['variant_reversed_order']}"
        )

    # Tabela wpływu
    lines.append("\n=== WPŁYW PROBLEMÓW NA WYNIKI ===")
    header = (
        f"{'Wariant zbioru':<52} {'Zdarz.':>6} {'Sprawy':>6} {'War.':>5} "
        f"{'Zgodne %':>8} {'Fitness':>7} {'Rework(sp.)':>11} {'Rework(pary)':>12}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for s in impact.snapshots:
        lines.append(
            f"{s.label:<52} {s.n_events:6d} {s.n_cases:6d} {s.n_variants:5d} "
            f"{s.conformant_pct:7.2f}% {s.log_fitness:7.4f} "
            f"{s.cases_with_any_rework:11d} {s.rework_activity_pairs_sum:12d}"
        )

    # Różnice rework per czynność: surowy vs bez duplikatów vs kompletny
    snap_by_key = _snap_map(impact)
    raw_rw = snap_by_key["raw"].rework_per_activity
    nodup_rw = snap_by_key["no_duplicates"].rework_per_activity
    comp_rw = snap_by_key["cleaned_complete"].rework_per_activity
    all_acts = sorted(set(raw_rw) | set(nodup_rw) | set(comp_rw))
    if all_acts:
        lines.append("\nPowtórzone czynności (liczba spraw, get_rework_cases_per_activity):")
        lines.append(f"  {'Czynność':<10} {'Surowy':>8} {'Bez dup.':>10} {'Różnica':>9} {'Kompletne':>11}")
        for act in all_acts:
            r_v = raw_rw.get(act, 0)
            nd_v = nodup_rw.get(act, 0)
            c_v = comp_rw.get(act, 0)
            lines.append(f"  {act:<10} {r_v:8d} {nd_v:10d} {nd_v - r_v:+9d} {c_v:11d}")

    # Decyzje
    lines.append("\n=== DECYZJE I UZASADNIENIA ===")
    for dec in decisions:
        lines.append(f"  * {dec['problem']} -> {dec['decyzja']}")
        lines.append(f"    {dec['uzasadnienie']}")

    return "\n".join(lines) + "\n"


def save_quality_artifacts(
    quality: QualityIssuesReport,
    impact: CleaningAndImpactResult,
    decisions: list[dict[str, str]],
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "raport_jakosc_4_2.txt"
    json_path = out_dir / "jakosc_4_2.json"
    impact_csv = out_dir / "wplyw_problemow_4_2.csv"
    rework_csv = out_dir / "rework_porownanie_4_2.csv"

    txt_path.write_text(format_quality_report(quality, impact, decisions), encoding="utf-8")

    payload = {
        "quality": {
            **asdict(quality),
            "duplicates": {
                **asdict(quality.duplicates),
                "dropped_event_ids": sorted(quality.duplicates.dropped_event_ids),
            },
        },
        "impact": {
            "snapshots": [asdict(s) for s in impact.snapshots],
            "no_system_dropped_empty_cases": impact.no_system_dropped_empty_cases,
            "ties_reversed_changed_variant_cases": impact.ties_reversed_changed_variant_cases,
            "ties_reversed_flipped_conformance_cases": impact.ties_reversed_flipped_conformance_cases,
            "ties_reversed_flip_samples": impact.ties_reversed_flip_samples,
        },
        "decisions": decisions,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with impact_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "key",
                "label",
                "n_events",
                "n_cases",
                "n_variants",
                "n_conformant_cases",
                "conformant_pct",
                "log_fitness",
                "mean_trace_fitness",
                "cases_with_any_rework",
                "rework_any_pct",
                "rework_activity_pairs_sum",
            ]
        )
        for s in impact.snapshots:
            writer.writerow(
                [
                    s.key,
                    s.label,
                    s.n_events,
                    s.n_cases,
                    s.n_variants,
                    s.n_conformant_cases,
                    s.conformant_pct,
                    s.log_fitness,
                    s.mean_trace_fitness,
                    s.cases_with_any_rework,
                    s.rework_any_pct,
                    s.rework_activity_pairs_sum,
                ]
            )

    all_acts = sorted(set().union(*(s.rework_per_activity.keys() for s in impact.snapshots)))
    with rework_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["activity", *[s.key for s in impact.snapshots]])
        for act in all_acts:
            writer.writerow([act, *[s.rework_per_activity.get(act, 0) for s in impact.snapshots]])

    return {
        "txt": txt_path,
        "json": json_path,
        "impact_csv": impact_csv,
        "rework_csv": rework_csv,
    }


def _plot_incomplete_months(quality: QualityIssuesReport, out_path: Path) -> None:
    rows = quality.incomplete_cases.monthly_breakdown
    fig, ax1 = plt.subplots(figsize=(10.5, 4.6))
    if rows:
        months = [r["month"] for r in rows]
        totals = [r["total_cases"] for r in rows]
        incs = [r["incomplete_cases"] for r in rows]
        pcts = [r["incomplete_pct"] for r in rows]
        x = np.arange(len(months))

        ax1.bar(x, totals, color="#d0dce3", label="Wszystkie sprawy (po czyszczeniu)")
        ax1.bar(x, incs, color="#c44e52", label="Sprawy niekompletne")
        ax1.set_xticks(x)
        ax1.set_xticklabels(months, rotation=45, ha="right")
        ax1.set_ylabel("Liczba spraw")
        ax1.grid(axis="y", alpha=0.25)

        ax2 = ax1.twinx()
        ax2.plot(x, pcts, color="#2c3e50", marker="o", linewidth=1.6, label="% niekompletnych")
        ax2.set_ylabel("Odsetek niekompletnych [%]")
        ax2.set_ylim(0, max(100.0, max(pcts) * 1.15 if pcts else 10.0))

        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=False, fontsize=8.5)
    else:
        ax1.text(0.5, 0.5, "Brak spraw niekompletnych", ha="center", va="center")

    ax1.set_title("Sprawy niekompletne według miesiąca rozpoczęcia")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_incomplete_last_activities(quality: QualityIssuesReport, out_path: Path) -> None:
    counts = quality.incomplete_cases.last_activity_counts
    fig, ax = plt.subplots(figsize=(9, 4.4))
    if counts:
        items = list(counts.items())[::-1]
        labels = [k for k, _ in items]
        vals = [v for _, v in items]
        bars = ax.barh(labels, vals, color="#b85d43")
        xmax = max(vals)
        for bar, val in zip(bars, vals):
            ax.text(val + xmax * 0.02, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=9)
        ax.set_xlim(0, xmax * 1.18)
        ax.set_xlabel("Liczba spraw niekompletnych")
        ax.grid(axis="x", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "Brak spraw niekompletnych", ha="center", va="center")

    ax.set_title("Ostatnia czynność w sprawach niekompletnych")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_system_accounts(quality: QualityIssuesReport, out_path: Path) -> None:
    details = [d for d in quality.system_accounts.details if d.n_events > 0]
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    if details:
        acts = sorted(set().union(*(d.activity_counts.keys() for d in details)))
        x = np.arange(len(acts))
        width = 0.8 / len(details)
        palette = ["#3b6f8e", "#4c7a6b", "#9b6b43", "#7a5b88", "#6d8299"]
        for i, d in enumerate(details):
            vals = [d.activity_counts.get(a, 0) for a in acts]
            offset = (i - (len(details) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=d.account, color=palette[i % len(palette)])
        ax.set_xticks(x)
        ax.set_xticklabels(acts, rotation=30, ha="right")
        ax.set_ylabel("Liczba zdarzeń")
        ax.legend(frameon=False, title="Konto systemowe")
        ax.grid(axis="y", alpha=0.25)
    else:
        ax.text(0.5, 0.5, "Brak zdarzeń wykonanych przez konta systemowe", ha="center", va="center")

    ax.set_title("Czynności wykonywane przez konta systemowe")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_cleaning_impact(impact: CleaningAndImpactResult, out_path: Path) -> None:
    short_labels = {
        "raw": "Surowy",
        "no_duplicates": "Bez dup.",
        "no_test_cases_only": "Bez test.",
        "cleaned_all": "Po czyszcz.",
        "cleaned_complete": "Kompletne",
        "complete_no_system": "Kompl.\nbez sys.",
        "complete_ties_reversed": "Kompl.\nodwr. rem.",
    }
    snaps = impact.snapshots
    labels = [short_labels.get(s.key, s.key) for s in snaps]
    x = np.arange(len(snaps))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    configs = [
        ("Liczba wariantów", [s.n_variants for s in snaps], "#3b6f8e", "{:d}"),
        ("Zgodne sprawy [%]", [s.conformant_pct for s in snaps], "#4c7a6b", "{:.1f}%"),
        ("Sprawy z powt. czynnością", [s.cases_with_any_rework for s in snaps], "#9b5c43", "{:d}"),
    ]
    for ax, (title, vals, color, fmt) in zip(axes, configs):
        bars = ax.bar(x, vals, color=color, edgecolor="white", linewidth=0.6)
        ymax = max(vals) if vals else 1.0
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                v + ymax * 0.02,
                fmt.format(v),
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1.0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8.5)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Wpływ problemów jakości danych na kluczowe metryki", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def generate_quality_plots(
    quality: QualityIssuesReport,
    impact: CleaningAndImpactResult,
    out_dir: Path,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    p1 = out_dir / "niekompletne_start_miesiace.png"
    p2 = out_dir / "niekompletne_koncowe_czynnosci.png"
    p3 = out_dir / "konta_systemowe_czynnosci.png"
    p4 = out_dir / "wplyw_czyszczenia.png"

    _plot_incomplete_months(quality, p1)
    _plot_incomplete_last_activities(quality, p2)
    _plot_system_accounts(quality, p3)
    _plot_cleaning_impact(impact, p4)
    return [p1, p2, p3, p4]