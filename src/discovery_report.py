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

from discovery import FilteredLogSummary
from model_evaluation import ModelEvaluation
from tree_compare import TreeComparisonResult


def _fmt_float(val: float | None, digits: int = 4) -> str:
    return "n/d" if val is None else f"{val:.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    return "n/d" if val is None else f"{val:.2f}%"


def format_segment3_report(
    filtered_summary: FilteredLogSummary,
    dfg_info: dict[str, Any],
    evaluations: list[ModelEvaluation],
    best_reason: str,
    tree_cmp: TreeComparisonResult | None,
    artifact_warnings: list[str],
) -> str:
    lines: list[str] = ["=== RAPORT ODKRYWANIA I EWALUACJI MODELI (ZADANIE 4.3) ==="]

    lines.append(
        f"\nDziennik pełny (sprawy kompletne): {filtered_summary.n_cases_total} spraw, "
        f"{filtered_summary.n_variants_total} wariantów."
    )
    lines.append(
        f"Filtr wariantów >= {filtered_summary.min_coverage_ratio * 100:.1f}% spraw "
        f"(min. {filtered_summary.min_cases_per_variant} spraw/wariant): "
        f"{filtered_summary.n_cases_kept} spraw ({filtered_summary.share_cases_kept_pct:.2f}%), "
        f"{filtered_summary.n_variants_kept} wariantów."
    )
    lines.append(
        f"DFG: pełny ({dfg_info['n_activities_full']} czynności, {dfg_info['n_edges_full']} krawędzi) -> "
        f"uproszczony ({dfg_info['n_activities_simplified']} czynności, {dfg_info['n_edges_simplified']} krawędzi; "
        f"paths_pct={dfg_info['paths_pct']}, activities_pct={dfg_info['activities_pct']})."
    )
    if "graphviz_warning" in dfg_info:
        lines.append(f"UWAGA: {dfg_info['graphviz_warning']}")
    for w in artifact_warnings:
        lines.append(f"UWAGA: {w}")

    lines.append("\n=== TABELA EWALUACJI (NA WSZYSTKICH SPRAWACH KOMPLETNYCH) ===")
    header = (
        f"{'Model':<32} {'|P|':>3} {'|T|':>3} {'Soundness':<24} "
        f"{'Metoda':<10} {'Fit.':>6} {'Zgodne':>7} {'Prec.':>6} {'Gen.':>6} {'Simp.':>6} {'F1':>6}"
    )
    lines.append(header)
    lines.append("-" * len(header))
    for e in evaluations:
        lines.append(
            f"{e.label:<32} {e.n_places:3d} {e.n_transitions:3d} {e.soundness_status:<24} "
            f"{e.conformance_method:<10} {_fmt_float(e.fitness):>6} {_fmt_pct(e.fitting_traces_pct):>7} "
            f"{_fmt_float(e.precision):>6} {_fmt_float(e.generalization):>6} "
            f"{_fmt_float(e.simplicity):>6} {_fmt_float(e.f1_fit_prec):>6}"
        )

    notes_present = [e for e in evaluations if e.notes]
    if notes_present:
        lines.append("\nUwagi techniczne do ewaluacji:")
        for e in notes_present:
            for note in e.notes:
                lines.append(f"  - [{e.key}] {note}")

    lines.append("\n=== WYBÓR NAJLEPSZEGO MODELU ===")
    lines.append(f"  {best_reason}")

    if tree_cmp is not None:
        lines.append(
            f"\n=== PORÓWNANIE DRZEW PROCESU: {tree_cmp.target_label} vs Model normatywny ==="
        )
        lines.append(
            f"Czynności pominięte w modelu odkrytym ({len(tree_cmp.missing_in_target)}): "
            + (", ".join(tree_cmp.missing_in_target) if tree_cmp.missing_in_target else "brak")
        )
        if tree_cmp.extra_in_target:
            lines.append(
                f"Czynności dodatkowe w modelu odkrytym: {', '.join(tree_cmp.extra_in_target)}"
            )

        lines.append("\nPorównanie kluczowych konstrukcji:")
        for chk in tree_cmp.construct_checks:
            lines.append(f"  * [{chk['status'].upper()}] {chk['konstrukcja']}")
            lines.append(f"      Normatywny: {chk['model_normatywny']}")
            lines.append(f"      Odkryty   : {chk['model_odkryty']}")

        if tree_cmp.common_subtrees:
            lines.append("\nIdentyczne poddrzewa (niezależnie od kolejności dzieci w X / +):")
            for sub in tree_cmp.common_subtrees:
                lines.append(f"  - {sub}")

        lines.append("\nDrzewo modelu normatywnego (zapis zwarty):")
        lines.append(f"  {tree_cmp.normative_tree_str}")
        lines.append(f"\nDrzewo modelu odkrytego '{tree_cmp.target_label}' (zapis zwarty):")
        lines.append(f"  {tree_cmp.target_tree_str}")
    else:
        lines.append(
            "\nPorównanie drzewa procesu: nie udało się skonwertować wybranego modelu do drzewa procesu."
        )

    return "\n".join(lines) + "\n"


def save_segment3_artifacts(
    filtered_summary: FilteredLogSummary,
    dfg_info: dict[str, Any],
    evaluations: list[ModelEvaluation],
    best_reason: str,
    tree_cmp: TreeComparisonResult | None,
    artifact_warnings: list[str],
    out_dir: Path,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / "raport_odkrywanie_4_3.txt"
    json_path = out_dir / "odkrywanie_4_3.json"
    csv_path = out_dir / "ewaluacja_modeli_4_3.csv"

    txt_path.write_text(
        format_segment3_report(
            filtered_summary, dfg_info, evaluations, best_reason, tree_cmp, artifact_warnings
        ),
        encoding="utf-8",
    )

    payload = {
        "filtered_summary": asdict(filtered_summary),
        "dfg": dfg_info,
        "evaluations": [asdict(e) for e in evaluations],
        "best_model_selection": best_reason,
        "tree_comparison": asdict(tree_cmp) if tree_cmp is not None else None,
        "warnings": artifact_warnings,
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "key",
                "label",
                "algorithm",
                "source_log_label",
                "source_n_cases",
                "source_n_variants",
                "n_places",
                "n_transitions",
                "n_visible_transitions",
                "n_invisible_transitions",
                "n_arcs",
                "easy_sound",
                "soundness_status",
                "conformance_method",
                "fitness",
                "fitting_traces_pct",
                "precision",
                "precision_method",
                "generalization",
                "simplicity",
                "f1_fit_prec",
                "notes",
            ]
        )
        for e in evaluations:
            writer.writerow(
                [
                    e.key,
                    e.label,
                    e.algorithm,
                    e.source_log_label,
                    e.source_n_cases,
                    e.source_n_variants,
                    e.n_places,
                    e.n_transitions,
                    e.n_visible_transitions,
                    e.n_invisible_transitions,
                    e.n_arcs,
                    e.easy_sound,
                    e.soundness_status,
                    e.conformance_method,
                    e.fitness,
                    e.fitting_traces_pct,
                    e.precision,
                    e.precision_method,
                    e.generalization,
                    e.simplicity,
                    e.f1_fit_prec,
                    " | ".join(e.notes),
                ]
            )

    return {"txt": txt_path, "json": json_path, "csv": csv_path}


def plot_models_comparison(evaluations: list[ModelEvaluation], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [e.label for e in evaluations]
    x = np.arange(len(evaluations))

    metrics = [
        ("Fitness", [e.fitness if e.fitness is not None else 0.0 for e in evaluations], "#3b6f8e"),
        ("Precyzja", [e.precision if e.precision is not None else 0.0 for e in evaluations], "#4c7a6b"),
        ("Uogólnienie", [e.generalization if e.generalization is not None else 0.0 for e in evaluations], "#7a5b88"),
        ("Prostota", [e.simplicity if e.simplicity is not None else 0.0 for e in evaluations], "#b87643"),
    ]

    fig, ax = plt.subplots(figsize=(13.5, 5.4))
    width = 0.2
    for idx, (name, vals, color) in enumerate(metrics):
        offset = (idx - 1.5) * width
        ax.bar(x + offset, vals, width=width, label=name, color=color, edgecolor="white", linewidth=0.5)

    ax.set_ylim(0, 1.08)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.5)
    ax.set_ylabel("Wartość miary [0–1]")
    ax.set_title("Porównanie jakości modeli procesu (ewaluacja na wszystkich sprawach kompletnych)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0))

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path