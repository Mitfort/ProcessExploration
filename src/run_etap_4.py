from __future__ import annotations

import os

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

import argparse
from pathlib import Path
import sys

import pandas as pd

from cleaning_and_impact import run_cleaning_and_impact
from conformance import run_conformance_analysis
from conformance_time_report import (
    format_segment4_report,
    generate_segment4_plots,
    save_segment4_artifacts,
)
from converter import get_coded_normative_model, to_pm4py_dataframe
from discovery import dataframe_to_event_log
from models import DatasetDescription, DatasetValidationError
from parser import load_dataset
from quality_checks import run_quality_checks
from time_analysis import run_time_analysis


def _load_cleaned_complete(
    dataset_dir: Path, cleaned_pkl: Path | None
) -> tuple[pd.DataFrame, tuple, DatasetDescription]:
    dataset = load_dataset(dataset_dir)
    norm_tuple = get_coded_normative_model(dataset)

    if cleaned_pkl is not None and cleaned_pkl.is_file():
        print(f"Wczytano czysty dziennik spraw kompletnych z: {cleaned_pkl}")
        return pd.read_pickle(cleaned_pkl), norm_tuple, dataset.description

    print(
        f"Brak pliku {cleaned_pkl}; wykonuję wczytanie i czyszczenie zestawu {dataset_dir} w pamięci..."
    )
    raw_log = to_pm4py_dataframe(dataset)
    quality = run_quality_checks(raw_log, dataset.description)
    impact = run_cleaning_and_impact(raw_log, quality, dataset.description, *norm_tuple)
    return impact.cleaned_complete, norm_tuple, dataset.description


def main() -> int:
    if "PYTHONHASHSEED" not in os.environ:
        print(
            "UWAGA: zmienna środowiskowa PYTHONHASHSEED nie jest ustawiona; "
            "dla pełnej powtarzalności alignments uruchom z PYTHONHASHSEED=0.",
            file=sys.stderr,
        )

    arg_parser = argparse.ArgumentParser(
        description="Segment 4 (zadanie 4.4): zgodność (alignments vs TBR), czasy przejść DFG i terminowość."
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
        help="Ścieżka do czysty_kompletne.pkl z Segmentu 2",
    )
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Katalog wyjściowy (domyślnie: wyjscie_segment4_<katalog>)",
    )
    arg_parser.add_argument(
        "--dfg-paths-pct",
        type=float,
        default=0.25,
        help="Odsetek najczęstszych ścieżek zachowanych w uproszczonym DFG z czasami (domyślnie: 0.25)",
    )
    arg_parser.add_argument(
        "--no-precision",
        action="store_true",
        help="Pomiń liczenie precision_alignments (przyspiesza testowy przebieg)",
    )
    args = arg_parser.parse_args()

    cleaned_pkl = args.cleaned or Path(
        f"wyjscie_segment2_{args.dataset_dir.name}/czysty_kompletne.pkl"
    )
    out_dir = args.out or Path(f"wyjscie_segment4_{args.dataset_dir.name}")

    try:
        cleaned_complete, norm_tuple, description = _load_cleaned_complete(
            args.dataset_dir, cleaned_pkl
        )
    except DatasetValidationError as exc:
        print(f"BŁĄD WALIDACJI: {exc}", file=sys.stderr)
        return 1

    event_log = dataframe_to_event_log(cleaned_complete)

    conf_res = run_conformance_analysis(
        event_log,
        norm_tuple[0],
        norm_tuple[1],
        norm_tuple[2],
        code_to_name=description.code_to_name,
        compute_precision=not args.no_precision,
    )
    time_res = run_time_analysis(
        cleaned_complete,
        event_log,
        out_dir=out_dir,
        paths_pct=args.dfg_paths_pct,
    )

    artifact_paths = save_segment4_artifacts(conf_res, time_res, out_dir)
    plot_paths = generate_segment4_plots(conf_res, time_res, out_dir)

    print(format_segment4_report(conf_res, time_res))
    print(f"Zapisano raporty i tabele: {[str(p) for p in artifact_paths.values()]}")
    print(f"Zapisano wykresy: {[str(p) for p in plot_paths]}")
    if time_res.performance_dfg_files:
        print(f"Zapisano DFG z czasami: {time_res.performance_dfg_files}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())