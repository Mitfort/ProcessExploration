from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402

from models import DatasetDescription, LoadedDataset  # noqa: E402


def to_pm4py_dataframe(dataset: LoadedDataset) -> pd.DataFrame:
    name_to_code = dataset.description.name_to_code

    events_df = pd.DataFrame(
        [
            {
                "EventID": ev.event_id,
                "CaseID": ev.case_id,
                "Activity": name_to_code[ev.activity],
                "Timestamp": ev.timestamp,
                "Resource": ev.resource,
                "Group": ev.group,
            }
            for ev in dataset.events
        ]
    )
    events_df["EventID"] = events_df["EventID"].astype("int64")
    events_df["Timestamp"] = pd.to_datetime(events_df["Timestamp"], utc=True)

    cases_df = pd.DataFrame(
        [
            {
                "CaseID": c.case_id,
                "case:channel": c.channel,
                "case:department": c.department,
                "case:responsible": c.responsible,
                "case:deadline": c.deadline,
            }
            for c in dataset.cases
        ]
    )
    cases_df["case:deadline"] = pd.to_datetime(cases_df["case:deadline"], utc=True)

    merged = events_df.merge(cases_df, on="CaseID", how="inner")
    merged = merged.sort_values(
        ["CaseID", "Timestamp", "EventID"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)

    log = pm4py.format_dataframe(
        merged,
        case_id="CaseID",
        activity_key="Activity",
        timestamp_key="Timestamp",
    )
    log = log.rename(columns={"Resource": "org:resource", "Group": "org:group"})

    # Ponowne stabilne sortowanie gwarantuje rozstrzyganie remisów przez EventID
    log = log.sort_values(
        ["case:concept:name", "time:timestamp", "EventID"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    log["@@index"] = log.index
    return log


def get_coded_normative_model(dataset: LoadedDataset) -> tuple[Any, Any, Any]:
    net, im, fm = copy.deepcopy((dataset.norm_net, dataset.norm_im, dataset.norm_fm))
    name_to_code = dataset.description.name_to_code
    for transition in net.transitions:
        if transition.label is not None:
            transition.label = name_to_code[transition.label]
    return net, im, fm


def export_to_xes(
    log: pd.DataFrame,
    description: DatasetDescription,
    output_path: str | Path,
    *,
    use_full_names: bool = True,
) -> Path:
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    xes_df = log.copy()
    if use_full_names:
        xes_df["concept:name"] = xes_df["concept:name"].map(description.code_to_name)
        if "Activity" in xes_df.columns:
            xes_df["Activity"] = xes_df["Activity"].map(description.code_to_name)

    pm4py.write_xes(xes_df, str(out_path), case_id_key="case:concept:name")
    return out_path