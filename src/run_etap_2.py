from __future__ import annotations

import os

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

import argparse
from pathlib import Path
import sys

from cleaning_and_impact import run_cleaning_and_impact, save_cleaned_outputs
from converter import get_coded_normative_model, to_pm4py_dataframe
from models import DatasetValidationError
from parser import load_dataset
from quality_checks import run_quality_checks
from quality_report import (
    build_decisions,
    format_quality_report,
    generate_quality_plots,
    save_quality_artifacts,
)


def main() -> int:
    arg_parser = argparse.ArgumentParser(
        description="Segment 2 (zadanie 4.2): jakość danych, wpływ problemów i zapis czystego dziennika."
    )
    arg_parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=Path("data/k05"),
        help="Ścieżka do katalogu zestawu (domyślnie: data/k05)",
    )
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Katalog wyjściowy (domyślnie: wyjscie_segment2_<nazwa_katalogu>)",
    )
    arg_parser.add_argument(
        "--xes-codes",
        action="store_true",
        help="Zapisz w czystym pliku XES kody czynności zamiast pełnych nazw",
    )
    args = arg_parser.parse_args()

    out_dir = args.out or Path(f"wyjscie_segment2_{args.dataset_dir.name}")

    try:
        dataset = load_dataset(args.dataset_dir)
    except DatasetValidationError as exc:
        print(f"BŁĄD WALIDACJI: {exc}", file=sys.stderr)
        return 1

    raw_log = to_pm4py_dataframe(dataset)
    norm_net, norm_im, norm_fm = get_coded_normative_model(dataset)

    quality = run_quality_checks(raw_log, dataset.description)
    impact = run_cleaning_and_impact(
        raw_log, quality, dataset.description, norm_net, norm_im, norm_fm
    )
    decisions = build_decisions(quality, impact)

    cleaned_paths = save_cleaned_outputs(
        impact.cleaned_all,
        impact.cleaned_complete,
        dataset.description,
        out_dir,
        use_full_names_xes=not args.xes_codes,
    )
    artifact_paths = save_quality_artifacts(quality, impact, decisions, out_dir)
    plot_paths = generate_quality_plots(quality, impact, out_dir)

    print(format_quality_report(quality, impact, decisions))
    print(f"Zapisano czyste dzienniki: {[str(p) for p in cleaned_paths.values()]}")
    print(f"Zapisano raporty i tabele: {[str(p) for p in artifact_paths.values()]}")
    print(f"Zapisano wykresy: {[str(p) for p in plot_paths]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())