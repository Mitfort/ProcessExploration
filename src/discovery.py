from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Any

import pandas as pd

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402
from pm4py.algo.filtering.dfg import dfg_filtering  # noqa: E402
from pm4py.objects.log.obj import EventLog  # noqa: E402
from pm4py.visualization.dfg import visualizer as dfg_visualizer  # noqa: E402


@dataclass(frozen=True)
class DiscoveredModel:
    key: str
    label: str
    algorithm: str
    source_log_label: str
    source_n_cases: int
    source_n_variants: int
    net: Any
    im: Any
    fm: Any
    tree: Any | None
    sound_by_construction: bool
    noise_threshold: float | None = None


@dataclass(frozen=True)
class FilteredLogSummary:
    min_coverage_ratio: float
    n_cases_total: int
    n_cases_kept: int
    share_cases_kept_pct: float
    n_variants_total: int
    n_variants_kept: int
    min_cases_per_variant: int


def is_graphviz_available() -> bool:
    return shutil.which("dot") is not None


def _count_variants(event_log: EventLog) -> int:
    return len({tuple(ev["concept:name"] for ev in trace) for trace in event_log})


def filter_log_min_variant_coverage(
    event_log: EventLog, min_coverage: float = 0.01
) -> tuple[EventLog, FilteredLogSummary]:
    n_total = len(event_log)
    variants_total = _count_variants(event_log)
    filtered: EventLog = pm4py.filter_variants_by_coverage_percentage(
        event_log, min_coverage_percentage=min_coverage
    )
    n_kept = len(filtered)
    variants_kept = _count_variants(filtered)
    min_cases = int(-(-n_total * min_coverage // 1)) if n_total > 0 else 0  # ceil

    summary = FilteredLogSummary(
        min_coverage_ratio=min_coverage,
        n_cases_total=n_total,
        n_cases_kept=n_kept,
        share_cases_kept_pct=round(100.0 * n_kept / n_total, 2) if n_total > 0 else 0.0,
        n_variants_total=variants_total,
        n_variants_kept=variants_kept,
        min_cases_per_variant=min_cases,
    )
    return filtered, summary


def discover_and_save_dfgs(
    event_log: EventLog,
    out_dir: Path,
    *,
    paths_pct: float = 0.25,
    activities_pct: float = 1.0,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dfg_full, sa_full, ea_full = pm4py.discover_dfg(event_log)
    act_count_full = pm4py.get_event_attribute_values(event_log, "concept:name")

    dfg_s, sa_s, ea_s, act_count_s = dfg_filtering.filter_dfg_on_activities_percentage(
        dict(dfg_full), dict(sa_full), dict(ea_full), dict(act_count_full), activities_pct
    )
    dfg_s, sa_s, ea_s, act_count_s = dfg_filtering.filter_dfg_on_paths_percentage(
        dfg_s, sa_s, ea_s, act_count_s, paths_pct
    )

    result: dict[str, Any] = {
        "n_edges_full": len(dfg_full),
        "n_edges_simplified": len(dfg_s),
        "n_activities_full": len(act_count_full),
        "n_activities_simplified": len(act_count_s),
        "paths_pct": paths_pct,
        "activities_pct": activities_pct,
        "saved_files": [],
    }

    if not is_graphviz_available():
        result["graphviz_warning"] = "Brak programu 'dot' (Graphviz) w PATH — pominięto renderowanie PNG dla DFG."
        return result

    freq_params = dfg_visualizer.Variants.FREQUENCY.value.Parameters
    for filename, dfg_obj, sa_obj, ea_obj, ac_obj in [
        ("dfg_uproszczony.png", dfg_s, sa_s, ea_s, act_count_s),
        ("dfg_pelny.png", dfg_full, sa_full, ea_full, act_count_full),
    ]:
        out_path = out_dir / filename
        gviz = dfg_visualizer.apply(
            dfg_obj,
            activities_count=ac_obj,
            parameters={
                freq_params.START_ACTIVITIES: sa_obj,
                freq_params.END_ACTIVITIES: ea_obj,
                freq_params.FORMAT: "png",
            },
        )
        dfg_visualizer.save(gviz, str(out_path))
        result["saved_files"].append(str(out_path))

    return result


def _noise_key(thr: float) -> str:
    return f"{int(round(thr * 100)):03d}"


def discover_all_models(
    event_log_full: EventLog,
    event_log_1pct: EventLog,
    normative_tuple: tuple[Any, Any, Any],
    *,
    noise_thresholds: tuple[float, ...] = (0.1, 0.2, 0.3),
    filtered_imf_threshold: float = 0.2,
    dependency_threshold: float = 0.5,
) -> list[DiscoveredModel]:
    n_full = len(event_log_full)
    v_full = _count_variants(event_log_full)
    n_1pct = len(event_log_1pct)
    v_1pct = _count_variants(event_log_1pct)

    norm_net, norm_im, norm_fm = normative_tuple
    models: list[DiscoveredModel] = [
        DiscoveredModel(
            key="normative",
            label="Model normatywny",
            algorithm="PNML (normatywny)",
            source_log_label="specyfikacja",
            source_n_cases=0,
            source_n_variants=0,
            net=norm_net,
            im=norm_im,
            fm=norm_fm,
            tree=None,
            sound_by_construction=False,
        )
    ]

    # 1. Pełny dziennik spraw kompletnych: Heurystyczny, IM, IMf (>= 3 progi szumu)
    h_net, h_im, h_fm = pm4py.discover_petri_net_heuristics(
        event_log_full, dependency_threshold=dependency_threshold
    )
    models.append(
        DiscoveredModel(
            key="heur_full",
            label=f"Heurystyczny (pełny, dep={dependency_threshold})",
            algorithm="Heuristics Miner",
            source_log_label="pełny (kompletne)",
            source_n_cases=n_full,
            source_n_variants=v_full,
            net=h_net,
            im=h_im,
            fm=h_fm,
            tree=None,
            sound_by_construction=False,
        )
    )

    im_tree = pm4py.discover_process_tree_inductive(event_log_full, noise_threshold=0.0)
    im_net, im_im, im_fm = pm4py.convert_to_petri_net(im_tree)
    models.append(
        DiscoveredModel(
            key="im_full",
            label="IM (pełny)",
            algorithm="Inductive Miner",
            source_log_label="pełny (kompletne)",
            source_n_cases=n_full,
            source_n_variants=v_full,
            net=im_net,
            im=im_im,
            fm=im_fm,
            tree=im_tree,
            sound_by_construction=True,
            noise_threshold=0.0,
        )
    )

    for thr in noise_thresholds:
        thr_f = float(thr)
        tree = pm4py.discover_process_tree_inductive(event_log_full, noise_threshold=thr_f)
        net, im, fm = pm4py.convert_to_petri_net(tree)
        models.append(
            DiscoveredModel(
                key=f"imf_{_noise_key(thr_f)}_full",
                label=f"IMf {thr_f:.2f} (pełny)",
                algorithm="Inductive Miner infrequent",
                source_log_label="pełny (kompletne)",
                source_n_cases=n_full,
                source_n_variants=v_full,
                net=net,
                im=im,
                fm=fm,
                tree=tree,
                sound_by_construction=True,
                noise_threshold=thr_f,
            )
        )

    # 2. Podzbiór wariantów >= 1% spraw: Alpha, IM, IMf
    a_net, a_im, a_fm = pm4py.discover_petri_net_alpha(event_log_1pct)
    models.append(
        DiscoveredModel(
            key="alpha_1pct",
            label="Alpha (warianty ≥1%)",
            algorithm="Alpha Miner",
            source_log_label="warianty ≥1%",
            source_n_cases=n_1pct,
            source_n_variants=v_1pct,
            net=a_net,
            im=a_im,
            fm=a_fm,
            tree=None,
            sound_by_construction=False,
        )
    )

    im1_tree = pm4py.discover_process_tree_inductive(event_log_1pct, noise_threshold=0.0)
    im1_net, im1_im, im1_fm = pm4py.convert_to_petri_net(im1_tree)
    models.append(
        DiscoveredModel(
            key="im_1pct",
            label="IM (warianty ≥1%)",
            algorithm="Inductive Miner",
            source_log_label="warianty ≥1%",
            source_n_cases=n_1pct,
            source_n_variants=v_1pct,
            net=im1_net,
            im=im1_im,
            fm=im1_fm,
            tree=im1_tree,
            sound_by_construction=True,
            noise_threshold=0.0,
        )
    )

    thr1 = float(filtered_imf_threshold)
    imf1_tree = pm4py.discover_process_tree_inductive(event_log_1pct, noise_threshold=thr1)
    imf1_net, imf1_im, imf1_fm = pm4py.convert_to_petri_net(imf1_tree)
    models.append(
        DiscoveredModel(
            key=f"imf_{_noise_key(thr1)}_1pct",
            label=f"IMf {thr1:.2f} (warianty ≥1%)",
            algorithm="Inductive Miner infrequent",
            source_log_label="warianty ≥1%",
            source_n_cases=n_1pct,
            source_n_variants=v_1pct,
            net=imf1_net,
            im=imf1_im,
            fm=imf1_fm,
            tree=imf1_tree,
            sound_by_construction=True,
            noise_threshold=thr1,
        )
    )

    return models


def save_model_artifacts(
    models: list[DiscoveredModel], out_dir: Path
) -> dict[str, Any]:
    pnml_dir = out_dir / "modele_pnml"
    ptml_dir = out_dir / "drzewa_ptml"
    net_img_dir = out_dir / "sieci_png"
    tree_img_dir = out_dir / "drzewa_png"
    pnml_dir.mkdir(parents=True, exist_ok=True)
    ptml_dir.mkdir(parents=True, exist_ok=True)

    has_dot = is_graphviz_available()
    if has_dot:
        net_img_dir.mkdir(parents=True, exist_ok=True)
        tree_img_dir.mkdir(parents=True, exist_ok=True)

    saved_pnml: list[str] = []
    saved_ptml: list[str] = []
    saved_images: list[str] = []
    warnings: list[str] = []

    if not has_dot:
        warnings.append(
            "Brak programu 'dot' (Graphviz) w PATH — zapisano pliki .pnml/.ptml, ale pominięto PNG sieci i drzew."
        )

    for m in models:
        pnml_path = pnml_dir / f"{m.key}.pnml"
        try:
            pm4py.write_pnml(m.net, m.im, m.fm, str(pnml_path))
            saved_pnml.append(str(pnml_path))
        except Exception as exc:
            warnings.append(f"Nie udało się zapisać PNML dla {m.key}: {exc}")

        if m.tree is not None:
            ptml_path = ptml_dir / f"{m.key}.ptml"
            try:
                pm4py.write_ptml(m.tree, str(ptml_path))
                saved_ptml.append(str(ptml_path))
            except Exception as exc:
                warnings.append(f"Nie udało się zapisać PTML dla {m.key}: {exc}")

        if has_dot:
            net_png = net_img_dir / f"{m.key}.png"
            try:
                pm4py.save_vis_petri_net(m.net, m.im, m.fm, str(net_png))
                saved_images.append(str(net_png))
            except Exception as exc:
                warnings.append(f"Nie udało się narysować sieci {m.key}: {exc}")

            if m.tree is not None:
                tree_png = tree_img_dir / f"{m.key}.png"
                try:
                    pm4py.save_vis_process_tree(m.tree, str(tree_png))
                    saved_images.append(str(tree_png))
                except Exception as exc:
                    warnings.append(f"Nie udało się narysować drzewa {m.key}: {exc}")

    return {
        "saved_pnml": saved_pnml,
        "saved_ptml": saved_ptml,
        "saved_images": saved_images,
        "warnings": warnings,
    }


def dataframe_to_event_log(df: pd.DataFrame) -> EventLog:
    ordered = df.sort_values(
        ["case:concept:name", "time:timestamp", "EventID"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return pm4py.convert_to_event_log(ordered)