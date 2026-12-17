from __future__ import annotations

import os

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

import argparse
from pathlib import Path
import sys

import pandas as pd

from cleaning_and_impact import run_cleaning_and_impact
from converter import get_coded_normative_model, to_pm4py_dataframe
from discovery import (
    dataframe_to_event_log,
    discover_all_models,
    discover_and_save_dfgs,
    filter_log_min_variant_coverage,
    save_model_artifacts,
)
from discovery_report import (
    format_segment3_report,
    plot_models_comparison,
    save_segment3_artifacts,
)
from model_evaluation import evaluate_all_models, select_best_discovered_model
from models import DatasetValidationError
from parser import load_dataset
from quality_checks import run_quality_checks
from tree_compare import compare_with_normative_tree


def _load_cleaned_complete(dataset_dir: Path, cleaned_pkl: Path | None) -> tuple[pd.DataFrame, tuple]:
    dataset = load_dataset(dataset_dir)
    norm_tuple = get_coded_normative_model(dataset)

    if cleaned_pkl is not None and cleaned_pkl.is_file():
        print(f"Wczytano czysty dziennik spraw kompletnych z: {cleaned_pkl}")
        return pd.read_pickle(cleaned_pkl), norm_tuple

    print(
        f"Brak pliku {cleaned_pkl}; wykonuję wczytanie i czyszczenie zestawu {dataset_dir} w pamięci..."
    )
    raw_log = to_pm4py_dataframe(dataset)
    quality = run_quality_checks(raw_log, dataset.description)
    impact = run_cleaning_and_impact(
        raw_log, quality, dataset.description, *norm_tuple
    )
    return impact.cleaned_complete, norm_tuple


def main() -> int:
    arg_parser = argparse.ArgumentParser(
        description="Segment 3 (zadanie 4.3): odkrywanie modeli, ewaluacja i porównanie drzew procesu."
    )
    arg_parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=Path("data/k05"),
        help="Ścieżka do katalogu zestawu (domyślnie: data/k05)",
    )
    arg_parser.add_argument(
        "--cleaned",
        type=Path,
        default=None,
        help="Ścieżka do czysty_kompletne.pkl z Segmentu 2 (domyślnie: wyjscie_segment2_<katalog>/czysty_kompletne.pkl)",
    )
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Katalog wyjściowy (domyślnie: wyjscie_segment3_<katalog>)",
    )
    arg_parser.add_argument(
        "--noise-thresholds",
        type=float,
        nargs="+",
        default=[0.1, 0.2, 0.3],
        help="Co najmniej 3 progi szumu dla IMf na pełnym dzienniku (domyślnie: 0.1 0.2 0.3)",
    )
    arg_parser.add_argument(
        "--filtered-imf-threshold",
        type=float,
        default=0.2,
        help="Próg szumu dla IMf na wariantach >=1%% spraw (domyślnie: 0.2)",
    )
    arg_parser.add_argument(
        "--dfg-paths-pct",
        type=float,
        default=0.25,
        help="Odsetek najczęstszych ścieżek zachowanych w uproszczonym DFG (domyślnie: 0.25)",
    )
    arg_parser.add_argument(
        "--soundness-timeout",
        type=int,
        default=30,
        help="Limit czasu w sekundach na Woflan dla jednej sieci (domyślnie: 30)",
    )
    arg_parser.add_argument(
        "--verify-im-soundness",
        action="store_true",
        help="Wymuś uruchamianie Woflan również dla modeli IM/IMf (zwykle niezalecane — są poprawne z konstrukcji)",
    )
    arg_parser.add_argument(
        "--compare-model",
        type=str,
        default=None,
        help="Klucz modelu do porównania drzewa z modelem normatywnym (np. imf_020_1pct)",
    )
    args = arg_parser.parse_args()

    if len(args.noise_thresholds) < 3:
        print("BŁĄD: podaj co najmniej 3 progi szumu (--noise-thresholds).", file=sys.stderr)
        return 1

    cleaned_pkl = args.cleaned or Path(
        f"wyjscie_segment2_{args.dataset_dir.name}/czysty_kompletne.pkl"
    )
    out_dir = args.out or Path(f"wyjscie_segment3_{args.dataset_dir.name}")

    try:
        cleaned_complete, norm_tuple = _load_cleaned_complete(args.dataset_dir, cleaned_pkl)
    except DatasetValidationError as exc:
        print(f"BŁĄD WALIDACJI: {exc}", file=sys.stderr)
        return 1

    event_log_full = dataframe_to_event_log(cleaned_complete)
    event_log_1pct, filtered_summary = filter_log_min_variant_coverage(event_log_full, 0.01)

    dfg_info = discover_and_save_dfgs(
        event_log_full, out_dir, paths_pct=args.dfg_paths_pct
    )

    models = discover_all_models(
        event_log_full,
        event_log_1pct,
        norm_tuple,
        noise_thresholds=tuple(args.noise_thresholds),
        filtered_imf_threshold=args.filtered_imf_threshold,
    )
    artifact_info = save_model_artifacts(models, out_dir)

    evaluations = evaluate_all_models(
        models,
        event_log_full,
        soundness_timeout=args.soundness_timeout,
        verify_im_soundness=args.verify_im_soundness,
    )

    try:
        best_eval, best_reason = select_best_discovered_model(
            evaluations, preferred_key=args.compare_model
        )
    except ValueError as exc:
        print(f"BŁĄD: {exc}", file=sys.stderr)
        return 1

    tree_cmp = None
    if best_eval is not None:
        model_by_key = {m.key: m for m in models}
        chosen_model = model_by_key[best_eval.key]
        tree_cmp = compare_with_normative_tree(
            norm_tuple[0],
            norm_tuple[1],
            norm_tuple[2],
            chosen_model.key,
            chosen_model.label,
            chosen_model.tree,
            (chosen_model.net, chosen_model.im, chosen_model.fm),
        )

    report_files = save_segment3_artifacts(
        filtered_summary,
        dfg_info,
        evaluations,
        best_reason,
        tree_cmp,
        artifact_info["warnings"],
        out_dir,
    )
    chart_path = plot_models_comparison(evaluations, out_dir / "porownanie_modeli_4_3.png")

    print(
        format_segment3_report(
            filtered_summary,
            dfg_info,
            evaluations,
            best_reason,
            tree_cmp,
            artifact_info["warnings"],
        )
    )
    print(f"Zapisano raporty: {[str(p) for p in report_files.values()]}")
    print(f"Zapisano wykres porównawczy: {chart_path}")
    print(f"Zapisano modele PNML/PTML/PNG w: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())