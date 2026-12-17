from __future__ import annotations

import os

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")

import argparse
import json
from pathlib import Path
import sys
import time

from cleaning_and_impact import run_cleaning_and_impact, save_cleaned_outputs
from conformance import run_conformance_analysis
from conformance_time_report import (
    generate_segment4_plots,
    save_segment4_artifacts,
)
from converter import export_to_xes, get_coded_normative_model, to_pm4py_dataframe
from discovery import (
    dataframe_to_event_log,
    discover_all_models,
    discover_and_save_dfgs,
    filter_log_min_variant_coverage,
    save_model_artifacts,
)
from discovery_report import (
    plot_models_comparison,
    save_segment3_artifacts,
)
from model_evaluation import evaluate_all_models, select_best_discovered_model
from models import DatasetValidationError
from parser import load_dataset
from quality_checks import run_quality_checks
from quality_report import (
    build_decisions,
    generate_quality_plots,
    save_quality_artifacts,
)
from stats_and_plots import (
    compute_summary_stats,
    generate_plots,
    save_stats_files,
)
from time_analysis import run_time_analysis
from tree_compare import compare_with_normative_tree

# Katalog główny projektu (poziom wyżej niż src/)
BASE_DIR = Path(__file__).resolve().parent.parent


def _write_project_summary(summary: dict, out_root: Path) -> tuple[Path, Path]:
    json_path = out_root / "podsumowanie_projektu.json"
    txt_path = out_root / "podsumowanie_projektu.txt"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    s1 = summary["segment_1"]
    s2 = summary["segment_2"]
    s3 = summary["segment_3"]
    s4 = summary["segment_4"]
    timings = summary["timings_s"]

    lines = [
        f"=== PODSUMOWANIE PROJEKTU (PRÓG 4 PKT) — ZESTAW: {summary['dataset_dir']} ===",
        f"Łączny czas wykonania: {timings['total']:.2f} s "
        f"(S1: {timings['segment_1']:.2f} s, S2: {timings['segment_2']:.2f} s, "
        f"S3: {timings['segment_3']:.2f} s, S4: {timings['segment_4']:.2f} s)",
        "",
        f"[4.1 Wczytywanie] spraw: {s1['n_cases']}, zdarzeń: {s1['n_events']}, "
        f"wariantów: {s1['n_variants']}, pracowników (bez kont sys.): {s1['n_workers_without_system']}, "
        f"okres: {s1['period_start_utc']} -> {s1['period_end_utc']}",
        f"[4.2 Jakość danych] duplikaty: {s2['duplicates_removed']} zdarzeń, "
        f"sprawy testowe: {s2['test_cases_removed']}, "
        f"po czyszczeniu: {s2['cleaned_all_events']} zdarzeń / {s2['cleaned_all_cases']} spraw / {s2['cleaned_all_variants']} wariantów, "
        f"niekompletne: {s2['incomplete_cases']}, "
        f"kompletne: {s2['complete_cases']} ({s2['complete_variants']} wariantów)",
        f"[4.3 Odkrywanie] najlepiej oceniony model (heurystycznie): {s3['best_model_label']} "
        f"(fitness={s3['best_model_fitness']}, precyzja={s3['best_model_precision']}, "
        f"soundness={s3['best_model_soundness']}); "
        f"warianty >=1%: {s3['filtered_1pct_cases']} spraw ({s3['filtered_1pct_variants']} wariantów)",
        f"[4.4 Zgodność] alignments: {s4['align_conformant_pct']:.2f}% zgodnych "
        f"(fitness={s4['align_log_fitness']:.4f}, precyzja={s4['align_precision']}); "
        f"TBR: {s4['tbr_fit_pct']:.2f}% zgodnych (fitness={s4['tbr_log_fitness']:.4f})",
        "[4.4 Odchylenia top 3] " + "; ".join(
            f"{d['deviation_set_str']} ({d['n_cases']} sp., np. {d['sample_case_id']})"
            for d in s4["top_3_deviations"]
        ),
        f"[4.4 Czasy i terminy] łączny czas oczekiwania: {s4['total_wait_days']:.1f} d "
        f"(top 5 przejść: {s4['top_wait_share_top5_pct']:.1f}%), "
        f"sprawy po terminie: {s4['deadline_overdue']}/{s4['deadline_cases']} ({s4['deadline_overdue_pct']:.2f}%)",
        "",
        "Katalogi z pełnymi raportami, tabelami CSV, modelami i wykresami:",
        f"  Segment 1: {summary['dirs']['segment_1']}",
        f"  Segment 2: {summary['dirs']['segment_2']}",
        f"  Segment 3: {summary['dirs']['segment_3']}",
        f"  Segment 4: {summary['dirs']['segment_4']}",
    ]
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return txt_path, json_path


def main() -> int:
    if "PYTHONHASHSEED" not in os.environ:
        print(
            "UWAGA: zmienna środowiskowa PYTHONHASHSEED nie jest ustawiona; "
            "dla pełnej powtarzalności alignments uruchom z PYTHONHASHSEED=0.",
            file=sys.stderr,
        )

    arg_parser = argparse.ArgumentParser(
        description="Uruchamia kompletny potok dla progu 4 punktów (zadania 4.1–4.4)."
    )
    arg_parser.add_argument(
        "dataset_dir",
        nargs="?",
        type=Path,
        default=BASE_DIR / "data" / "k05",
        help="Ścieżka do katalogu zestawu (domyślnie: ../data/k05 względem src/)",
    )
    arg_parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Główny katalog wyjściowy (domyślnie: ../wyjscie_<nazwa_katalogu> względem src/)",
    )
    arg_parser.add_argument(
        "--xes-codes",
        action="store_true",
        help="Zapisz w plikach XES kody czynności zamiast pełnych nazw",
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
        help="Odsetek najczęstszych ścieżek zachowanych w uproszczonych DFG (domyślnie: 0.25)",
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
        help="Wymuś uruchamianie Woflan również dla modeli IM/IMf",
    )
    arg_parser.add_argument(
        "--compare-model",
        type=str,
        default=None,
        help="Klucz modelu do porównania drzewa procesu z modelem normatywnym",
    )
    arg_parser.add_argument(
        "--no-precision",
        action="store_true",
        help="Pomiń liczenie precision_alignments w zadaniu 4.4",
    )
    args = arg_parser.parse_args()

    if len(args.noise_thresholds) < 3:
        print("BŁĄD: podaj co najmniej 3 progi szumu (--noise-thresholds).", file=sys.stderr)
        return 1

    out_root = args.out or (BASE_DIR / f"wyjscie_{args.dataset_dir.name}")
    dir_s1 = out_root / "segment1_wczytywanie"
    dir_s2 = out_root / "segment2_jakosc"
    dir_s3 = out_root / "segment3_odkrywanie"
    dir_s4 = out_root / "segment4_zgodnosc_czasy"

    t_total_start = time.perf_counter()

    # === SEGMENT 1 (zadanie 4.1) ===
    print(f"[1/4] Wczytywanie, walidacja i statystyki wstępne ({args.dataset_dir})...")
    t0 = time.perf_counter()
    try:
        dataset = load_dataset(args.dataset_dir)
    except DatasetValidationError as exc:
        print(f"BŁĄD WALIDACJI: {exc}", file=sys.stderr)
        return 1

    raw_log = to_pm4py_dataframe(dataset)
    norm_tuple = get_coded_normative_model(dataset)

    export_to_xes(
        raw_log,
        dataset.description,
        dir_s1 / f"{dataset.directory.name}.xes",
        use_full_names=not args.xes_codes,
    )
    s1_stats = compute_summary_stats(raw_log, dataset.description)
    save_stats_files(s1_stats, dir_s1)
    generate_plots(raw_log, s1_stats, dir_s1)
    t_s1 = time.perf_counter() - t0
    print(f"      Gotowe ({t_s1:.2f} s) -> {dir_s1}")

    # === SEGMENT 2 (zadanie 4.2) ===
    print("[2/4] Jakość danych, wpływ problemów i czyszczenie dziennika...")
    t0 = time.perf_counter()
    quality = run_quality_checks(raw_log, dataset.description)
    impact = run_cleaning_and_impact(raw_log, quality, dataset.description, *norm_tuple)
    decisions = build_decisions(quality, impact)

    save_cleaned_outputs(
        impact.cleaned_all,
        impact.cleaned_complete,
        dataset.description,
        dir_s2,
        use_full_names_xes=not args.xes_codes,
    )
    save_quality_artifacts(quality, impact, decisions, dir_s2)
    generate_quality_plots(quality, impact, dir_s2)
    t_s2 = time.perf_counter() - t0
    print(f"      Gotowe ({t_s2:.2f} s) -> {dir_s2}")

    # === SEGMENT 3 (zadanie 4.3) ===
    print("[3/4] Odkrywanie modeli, ewaluacja i porównanie drzew procesu...")
    t0 = time.perf_counter()
    event_log_complete = dataframe_to_event_log(impact.cleaned_complete)
    event_log_1pct, filtered_summary = filter_log_min_variant_coverage(
        event_log_complete, 0.01
    )

    dfg_info = discover_and_save_dfgs(
        event_log_complete, dir_s3, paths_pct=args.dfg_paths_pct
    )
    models = discover_all_models(
        event_log_complete,
        event_log_1pct,
        norm_tuple,
        noise_thresholds=tuple(args.noise_thresholds),
        filtered_imf_threshold=args.filtered_imf_threshold,
    )
    artifact_info = save_model_artifacts(models, dir_s3)
    evaluations = evaluate_all_models(
        models,
        event_log_complete,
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
        chosen_model = {m.key: m for m in models}[best_eval.key]
        tree_cmp = compare_with_normative_tree(
            norm_tuple[0],
            norm_tuple[1],
            norm_tuple[2],
            chosen_model.key,
            chosen_model.label,
            chosen_model.tree,
            (chosen_model.net, chosen_model.im, chosen_model.fm),
        )
    save_segment3_artifacts(
        filtered_summary,
        dfg_info,
        evaluations,
        best_reason,
        tree_cmp,
        artifact_info["warnings"],
        dir_s3,
    )
    plot_models_comparison(evaluations, dir_s3 / "porownanie_modeli_4_3.png")
    t_s3 = time.perf_counter() - t0
    print(f"      Gotowe ({t_s3:.2f} s) -> {dir_s3}")

    # === SEGMENT 4 (zadanie 4.4) ===
    print("[4/4] Zgodność (alignments vs TBR), czasy przejść DFG i terminowość...")
    t0 = time.perf_counter()
    conf_res = run_conformance_analysis(
        event_log_complete,
        norm_tuple[0],
        norm_tuple[1],
        norm_tuple[2],
        code_to_name=dataset.description.code_to_name,
        compute_precision=not args.no_precision,
    )
    time_res = run_time_analysis(
        impact.cleaned_complete,
        event_log_complete,
        out_dir=dir_s4,
        paths_pct=args.dfg_paths_pct,
    )
    save_segment4_artifacts(conf_res, time_res, dir_s4)
    generate_segment4_plots(conf_res, time_res, dir_s4)
    t_s4 = time.perf_counter() - t0
    print(f"      Gotowe ({t_s4:.2f} s) -> {dir_s4}")

    t_total = time.perf_counter() - t_total_start
    snap_by_key = {s.key: s for s in impact.snapshots}
    summary = {
        "dataset_dir": str(args.dataset_dir),
        "timings_s": {
            "segment_1": round(t_s1, 2),
            "segment_2": round(t_s2, 2),
            "segment_3": round(t_s3, 2),
            "segment_4": round(t_s4, 2),
            "total": round(t_total, 2),
        },
        "dirs": {
            "segment_1": str(dir_s1),
            "segment_2": str(dir_s2),
            "segment_3": str(dir_s3),
            "segment_4": str(dir_s4),
        },
        "segment_1": {
            "n_cases": s1_stats["n_cases"],
            "n_events": s1_stats["n_events"],
            "n_variants": s1_stats["n_variants"],
            "n_workers_without_system": s1_stats["n_workers_without_system"],
            "period_start_utc": s1_stats["period_start_utc"],
            "period_end_utc": s1_stats["period_end_utc"],
        },
        "segment_2": {
            "duplicates_removed": quality.duplicates.n_excess_rows,
            "test_cases_removed": quality.test_cases.n_cases,
            "cleaned_all_events": snap_by_key["cleaned_all"].n_events,
            "cleaned_all_cases": snap_by_key["cleaned_all"].n_cases,
            "cleaned_all_variants": snap_by_key["cleaned_all"].n_variants,
            "incomplete_cases": quality.incomplete_cases.n_cases,
            "complete_cases": snap_by_key["cleaned_complete"].n_cases,
            "complete_variants": snap_by_key["cleaned_complete"].n_variants,
        },
        "segment_3": {
            "best_model_key": best_eval.key if best_eval else None,
            "best_model_label": best_eval.label if best_eval else "brak",
            "best_model_fitness": best_eval.fitness if best_eval else None,
            "best_model_precision": best_eval.precision if best_eval else None,
            "best_model_soundness": best_eval.soundness_status if best_eval else "n/d",
            "filtered_1pct_cases": filtered_summary.n_cases_kept,
            "filtered_1pct_variants": filtered_summary.n_variants_kept,
        },
        "segment_4": {
            "align_conformant_pct": conf_res.comparison.align_conformant_pct,
            "align_log_fitness": conf_res.comparison.align_log_fitness,
            "align_precision": conf_res.comparison.align_precision,
            "tbr_fit_pct": conf_res.comparison.tbr_fit_pct,
            "tbr_log_fitness": conf_res.comparison.tbr_log_fitness,
            "top_3_deviations": [
                {
                    "deviation_set_str": d.deviation_set_str,
                    "n_cases": d.n_cases,
                    "sample_case_id": d.sample_case_id,
                }
                for d in conf_res.deviation_sets[:3]
            ],
            "total_wait_days": time_res.total_wait_days,
            "top_wait_share_top5_pct": time_res.top_wait_share_top5_pct,
            "deadline_cases": time_res.deadline_overall_cases,
            "deadline_overdue": time_res.deadline_overall_overdue,
            "deadline_overdue_pct": time_res.deadline_overall_overdue_pct,
        },
    }

    txt_path, json_path = _write_project_summary(summary, out_root)
    print("\n" + txt_path.read_text(encoding="utf-8"))
    print(f"Zapisano podsumowanie JSON: {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())