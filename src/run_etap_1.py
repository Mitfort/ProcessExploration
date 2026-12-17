from __future__ import annotations

import os

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

import argparse
from pathlib import Path
import sys

from converter import export_to_xes, get_coded_normative_model, to_pm4py_dataframe
from models import DatasetValidationError
from parser import load_dataset
from stats_and_plots import (
    compute_summary_stats,
    format_stats_report,
    generate_plots,
    save_stats_files,
)


def main() -> int:
    arg_parser = argparse.ArgumentParser(
        description="Segment 1 (zadanie 4.1): walidacja, wczytywanie, eksport XES i statystyki wstępne."
    )
    arg_parser.add_argument(
        "dataset_dir",
        type=Path,
        help="Ścieżka do katalogu zestawu (np. przyklad lub zestawy/k07)",
    )
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=Path("wyjscie_segment1"),
        help="Katalog wyjściowy na plik XES, statystyki i wykresy",
    )
    arg_parser.add_argument(
        "--xes-codes",
        action="store_true",
        help="Zapisz w pliku XES kody czynności zamiast pełnych nazw",
    )
    args = arg_parser.parse_args()

    try:
        dataset = load_dataset(args.dataset_dir)
    except DatasetValidationError as exc:
        print(f"BŁĄD WALIDACJI: {exc}", file=sys.stderr)
        return 1

    log = to_pm4py_dataframe(dataset)
    _net_coded, _im, _fm = get_coded_normative_model(dataset)

    xes_path = export_to_xes(
        log,
        dataset.description,
        args.out / f"{dataset.directory.name}.xes",
        use_full_names=not args.xes_codes,
    )

    stats = compute_summary_stats(log, dataset.description)
    txt_path, json_path = save_stats_files(stats, args.out)
    plots = generate_plots(log, stats, args.out)

    print(format_stats_report(stats))
    print(f"Zapisano XES: {xes_path}")
    print(f"Zapisano statystyki: {txt_path}, {json_path}")
    print(f"Zapisano wykresy: {[str(p) for p in plots]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())