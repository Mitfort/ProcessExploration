from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd

from models import DatasetDescription

DUP_SUBSET: list[str] = [
    "case:concept:name",
    "concept:name",
    "time:timestamp",
    "org:resource",
    "org:group",
]


@dataclass(frozen=True)
class DuplicateReport:
    n_excess_rows: int
    n_rows_in_duplicate_groups: int
    n_unique_duplicated_signatures: int
    n_affected_cases: int
    by_date_utc: dict[str, int]
    by_activity: dict[str, int]
    by_resource: dict[str, int]
    event_id_gap_summary: dict[str, float] | None
    samples: list[dict[str, Any]]
    dropped_event_ids: frozenset[int]


@dataclass(frozen=True)
class TestCasesReport:
    case_ids: tuple[str, ...]
    n_cases: int
    n_events_raw: int
    n_events_after_dedup: int
    accounts_used: dict[str, int]
    partial_test_case_ids: tuple[str, ...]
    partial_test_details: list[dict[str, Any]]


@dataclass(frozen=True)
class IncompleteCasesReport:
    case_ids: tuple[str, ...]
    n_cases: int
    n_events: int
    share_of_cleaned_cases_pct: float
    last_activity_counts: dict[str, int]
    monthly_breakdown: list[dict[str, Any]]
    days_start_to_export: dict[str, float] | None
    days_last_to_export: dict[str, float] | None
    started_within_30d: int
    started_within_60d: int
    last_event_within_30d: int
    by_channel: dict[str, int]
    by_department: dict[str, int]
    top_variants: list[dict[str, Any]]
    sample_case_ids: list[str]


@dataclass(frozen=True)
class SystemAccountDetail:
    account: str
    n_events: int
    share_of_events_pct: float
    n_cases: int
    activity_counts: dict[str, int]
    group_counts: dict[str, int]
    as_first_event_cases: int
    as_last_event_cases: int
    sole_executor_cases: int


@dataclass(frozen=True)
class SystemAccountsReport:
    declared_accounts: tuple[str, ...]
    total_events: int
    share_of_events_pct: float
    n_cases_touched: int
    details: list[SystemAccountDetail]


@dataclass(frozen=True)
class TimestampTiesReport:
    label: str
    n_tie_groups: int
    n_events_in_ties: int
    n_cases_with_ties: int
    share_of_cases_pct: float
    n_groups_pure_duplicates: int
    n_groups_same_activity_diff_meta: int
    n_groups_with_distinct_activities: int
    top_activity_pairs: list[dict[str, Any]]
    bidirectional_pairs: list[dict[str, Any]]
    samples: list[dict[str, Any]]


@dataclass(frozen=True)
class QualityIssuesReport:
    duplicates: DuplicateReport
    test_cases: TestCasesReport
    incomplete_cases: IncompleteCasesReport
    system_accounts: SystemAccountsReport
    timestamp_ties_raw: TimestampTiesReport
    timestamp_ties_cleaned_all: TimestampTiesReport


def _sorted_value_counts(series: pd.Series) -> dict[str, int]:
    vc = series.value_counts()
    return {str(k): int(v) for k, v in sorted(vc.items(), key=lambda kv: (-int(kv[1]), str(kv[0])))}


def detect_duplicates(log: pd.DataFrame) -> DuplicateReport:
    dup_mask = log.duplicated(subset=DUP_SUBSET, keep="first")
    all_group_mask = log.duplicated(subset=DUP_SUBSET, keep=False)
    dup_rows = log.loc[dup_mask]

    if dup_rows.empty:
        return DuplicateReport(
            n_excess_rows=0,
            n_rows_in_duplicate_groups=0,
            n_unique_duplicated_signatures=0,
            n_affected_cases=0,
            by_date_utc={},
            by_activity={},
            by_resource={},
            event_id_gap_summary=None,
            samples=[],
            dropped_event_ids=frozenset(),
        )

    orig_rows = log.loc[(~dup_mask) & all_group_mask, [*DUP_SUBSET, "EventID"]].rename(
        columns={"EventID": "OrigEventID"}
    )
    merged = dup_rows[[*DUP_SUBSET, "EventID"]].merge(orig_rows, on=DUP_SUBSET, how="left")
    gaps = (merged["EventID"] - merged["OrigEventID"]).astype("int64")
    gap_summary = {
        "min": int(gaps.min()),
        "median": float(gaps.median()),
        "mean": round(float(gaps.mean()), 2),
        "max": int(gaps.max()),
    }

    by_date_series = (
        dup_rows["time:timestamp"]
        .dt.tz_convert("UTC")
        .dt.strftime("%Y-%m-%d")
        .value_counts()
        .sort_index()
    )
    by_date_utc = {str(k): int(v) for k, v in by_date_series.items()}

    samples: list[dict[str, Any]] = []
    for _, row in merged.head(10).iterrows():
        samples.append(
            {
                "case_id": str(row["case:concept:name"]),
                "activity": str(row["concept:name"]),
                "timestamp": row["time:timestamp"].strftime("%Y-%m-%d %H:%M:%S"),
                "resource": str(row["org:resource"]),
                "group": str(row["org:group"]),
                "orig_event_id": int(row["OrigEventID"]),
                "dup_event_id": int(row["EventID"]),
                "event_id_gap": int(row["EventID"] - row["OrigEventID"]),
            }
        )

    return DuplicateReport(
        n_excess_rows=int(len(dup_rows)),
        n_rows_in_duplicate_groups=int(all_group_mask.sum()),
        n_unique_duplicated_signatures=int(len(orig_rows)),
        n_affected_cases=int(dup_rows["case:concept:name"].nunique()),
        by_date_utc=by_date_utc,
        by_activity=_sorted_value_counts(dup_rows["concept:name"]),
        by_resource=_sorted_value_counts(dup_rows["org:resource"]),
        event_id_gap_summary=gap_summary,
        samples=samples,
        dropped_event_ids=frozenset(int(x) for x in dup_rows["EventID"].tolist()),
    )


def detect_test_cases(
    log: pd.DataFrame, dropped_dup_event_ids: frozenset[int] = frozenset()
) -> TestCasesReport:
    if log.empty:
        return TestCasesReport((), 0, 0, 0, {}, (), [])

    is_test = log["org:resource"].astype(str).str.contains("test", case=False, regex=False, na=False)
    grouped = is_test.groupby(log["case:concept:name"], sort=False)
    all_test = grouped.all()
    any_test = grouped.any()

    test_case_ids = tuple(sorted(all_test[all_test].index.astype(str).tolist()))
    partial_ids = tuple(sorted(any_test[any_test & ~all_test].index.astype(str).tolist()))

    test_events = log.loc[log["case:concept:name"].isin(test_case_ids)]
    n_events_after_dedup = int(
        (~test_events["EventID"].isin(dropped_dup_event_ids)).sum()
    )

    partial_details: list[dict[str, Any]] = []
    if partial_ids:
        partial_df = log.loc[log["case:concept:name"].isin(partial_ids)]
        for cid, grp in partial_df.groupby("case:concept:name", sort=True):
            res_series = grp["org:resource"].astype(str)
            test_mask = res_series.str.contains("test", case=False, regex=False, na=False)
            partial_details.append(
                {
                    "case_id": str(cid),
                    "n_events": int(len(grp)),
                    "n_test_events": int(test_mask.sum()),
                    "test_accounts": sorted(res_series[test_mask].unique().tolist()),
                    "other_accounts": sorted(res_series[~test_mask].unique().tolist()),
                }
            )

    return TestCasesReport(
        case_ids=test_case_ids,
        n_cases=len(test_case_ids),
        n_events_raw=int(len(test_events)),
        n_events_after_dedup=n_events_after_dedup,
        accounts_used=_sorted_value_counts(test_events["org:resource"]),
        partial_test_case_ids=partial_ids,
        partial_test_details=partial_details,
    )


def detect_incomplete_cases(
    log_cleaned_all: pd.DataFrame, description: DatasetDescription
) -> IncompleteCasesReport:
    if log_cleaned_all.empty:
        return IncompleteCasesReport(
            (), 0, 0, 0.0, {}, [], None, None, 0, 0, 0, {}, {}, [], []
        )

    case_groups = log_cleaned_all.groupby("case:concept:name", sort=False)
    first_rows = case_groups.head(1)
    last_rows = case_groups.tail(1)
    total_cases = int(len(last_rows))

    incomplete_mask = ~last_rows["concept:name"].isin(description.end_activity_codes)
    inc_last = last_rows.loc[incomplete_mask]
    inc_ids = tuple(sorted(inc_last["case:concept:name"].astype(str).tolist()))

    if not inc_ids:
        return IncompleteCasesReport(
            (), 0, 0, 0.0, {}, [], None, None, 0, 0, 0, {}, {}, [], []
        )

    inc_set = set(inc_ids)
    inc_first = first_rows.loc[first_rows["case:concept:name"].isin(inc_set)]
    inc_events = log_cleaned_all.loc[log_cleaned_all["case:concept:name"].isin(inc_set)]

    all_months = (
        first_rows["time:timestamp"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .dt.strftime("%Y-%m")
    )
    inc_months = (
        inc_first["time:timestamp"]
        .dt.tz_convert("UTC")
        .dt.tz_localize(None)
        .dt.strftime("%Y-%m")
    )
    all_mc = all_months.value_counts().sort_index()
    inc_mc = inc_months.value_counts().sort_index()

    min_m = pd.Timestamp(f"{all_mc.index.min()}-01")
    max_m = pd.Timestamp(f"{all_mc.index.max()}-01")
    monthly_breakdown: list[dict[str, Any]] = []
    for m in pd.date_range(min_m, max_m, freq="MS").strftime("%Y-%m"):
        tot = int(all_mc.get(m, 0))
        inc = int(inc_mc.get(m, 0))
        pct = round(100.0 * inc / tot, 2) if tot > 0 else 0.0
        monthly_breakdown.append(
            {"month": m, "total_cases": tot, "incomplete_cases": inc, "incomplete_pct": pct}
        )

    export_ts = pd.Timestamp(description.export_time)
    start_days = (export_ts - inc_first["time:timestamp"]).dt.total_seconds() / 86400.0
    last_days = (export_ts - inc_last["time:timestamp"]).dt.total_seconds() / 86400.0

    def _day_stats(s: pd.Series) -> dict[str, float]:
        return {
            "min": round(float(s.min()), 2),
            "q1": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "mean": round(float(s.mean()), 2),
            "q3": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
        }

    inc_variants = (
        inc_events.groupby("case:concept:name", sort=False)["concept:name"]
        .apply(tuple)
        .value_counts()
    )
    top_variants = [
        {"variant": " -> ".join(v), "cases": int(cnt)}
        for v, cnt in inc_variants.head(5).items()
    ]

    return IncompleteCasesReport(
        case_ids=inc_ids,
        n_cases=len(inc_ids),
        n_events=int(len(inc_events)),
        share_of_cleaned_cases_pct=round(100.0 * len(inc_ids) / total_cases, 2),
        last_activity_counts=_sorted_value_counts(inc_last["concept:name"]),
        monthly_breakdown=monthly_breakdown,
        days_start_to_export=_day_stats(start_days),
        days_last_to_export=_day_stats(last_days),
        started_within_30d=int((start_days <= 30.0).sum()),
        started_within_60d=int((start_days <= 60.0).sum()),
        last_event_within_30d=int((last_days <= 30.0).sum()),
        by_channel=_sorted_value_counts(inc_first["case:channel"]),
        by_department=_sorted_value_counts(inc_first["case:department"]),
        top_variants=top_variants,
        sample_case_ids=list(inc_ids[:5]),
    )


def detect_system_accounts(
    log_cleaned_all: pd.DataFrame, description: DatasetDescription
) -> SystemAccountsReport:
    declared = tuple(sorted(description.system_accounts))
    if log_cleaned_all.empty or not declared:
        return SystemAccountsReport(declared, 0, 0.0, 0, [])

    total_log_events = int(len(log_cleaned_all))
    case_groups = log_cleaned_all.groupby("case:concept:name", sort=False)
    first_res = case_groups.head(1)["org:resource"]
    last_res = case_groups.tail(1)["org:resource"]

    res_nunique = case_groups["org:resource"].nunique()
    single_res_cases = res_nunique[res_nunique == 1].index
    single_res_map = (
        log_cleaned_all.loc[log_cleaned_all["case:concept:name"].isin(single_res_cases)]
        .drop_duplicates(subset=["case:concept:name"])
        .set_index("case:concept:name")["org:resource"]
    )

    sys_events_all = log_cleaned_all.loc[log_cleaned_all["org:resource"].isin(declared)]
    details: list[SystemAccountDetail] = []
    for acc in declared:
        acc_df = log_cleaned_all.loc[log_cleaned_all["org:resource"] == acc]
        n_ev = int(len(acc_df))
        details.append(
            SystemAccountDetail(
                account=acc,
                n_events=n_ev,
                share_of_events_pct=round(100.0 * n_ev / total_log_events, 2)
                if total_log_events > 0
                else 0.0,
                n_cases=int(acc_df["case:concept:name"].nunique()),
                activity_counts=_sorted_value_counts(acc_df["concept:name"]),
                group_counts=_sorted_value_counts(acc_df["org:group"]),
                as_first_event_cases=int((first_res == acc).sum()),
                as_last_event_cases=int((last_res == acc).sum()),
                sole_executor_cases=int((single_res_map == acc).sum()),
            )
        )

    total_sys_ev = int(len(sys_events_all))
    return SystemAccountsReport(
        declared_accounts=declared,
        total_events=total_sys_ev,
        share_of_events_pct=round(100.0 * total_sys_ev / total_log_events, 2)
        if total_log_events > 0
        else 0.0,
        n_cases_touched=int(sys_events_all["case:concept:name"].nunique()),
        details=details,
    )


def detect_timestamp_ties(log: pd.DataFrame, label: str) -> TimestampTiesReport:
    if log.empty:
        return TimestampTiesReport(label, 0, 0, 0, 0.0, 0, 0, 0, [], [], [])

    total_cases = int(log["case:concept:name"].nunique())
    tie_mask = log.duplicated(subset=["case:concept:name", "time:timestamp"], keep=False)
    tie_rows = log.loc[tie_mask]

    if tie_rows.empty:
        return TimestampTiesReport(label, 0, 0, 0, 0.0, 0, 0, 0, [], [], [])

    n_tie_groups = 0
    n_pure_dup = 0
    n_same_act_diff_meta = 0
    n_distinct_act = 0
    pair_counts: Counter[tuple[str, str]] = Counter()
    samples: list[dict[str, Any]] = []

    for (cid, ts), grp in tie_rows.groupby(
        ["case:concept:name", "time:timestamp"], sort=True
    ):
        n_tie_groups += 1
        acts = grp["concept:name"].astype(str).tolist()
        sigs = set(
            zip(
                acts,
                grp["org:resource"].astype(str).tolist(),
                grp["org:group"].astype(str).tolist(),
            )
        )
        if len(sigs) == 1:
            n_pure_dup += 1
        elif len(set(acts)) == 1:
            n_same_act_diff_meta += 1
        else:
            n_distinct_act += 1

        for a, b in zip(acts, acts[1:]):
            pair_counts[(a, b)] += 1

        if len(samples) < 5:
            samples.append(
                {
                    "case_id": str(cid),
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "events": [
                        {
                            "event_id": int(r["EventID"]),
                            "activity": str(r["concept:name"]),
                            "resource": str(r["org:resource"]),
                            "group": str(r["org:group"]),
                        }
                        for _, r in grp.iterrows()
                    ],
                }
            )

    top_pairs = [
        {"pair": f"{a} -> {b}", "count": int(cnt)}
        for (a, b), cnt in pair_counts.most_common(10)
    ]

    bidirectional: list[dict[str, Any]] = []
    seen_undirected: set[tuple[str, str]] = set()
    for (a, b), cnt_ab in pair_counts.items():
        if a == b:
            continue
        key = (min(a, b), max(a, b))
        if key in seen_undirected:
            continue
        cnt_ba = pair_counts.get((b, a), 0)
        if cnt_ba > 0:
            seen_undirected.add(key)
            bidirectional.append(
                {
                    "a": key[0],
                    "b": key[1],
                    "count_ab": int(pair_counts[(key[0], key[1])]),
                    "count_ba": int(pair_counts[(key[1], key[0])]),
                }
            )
    bidirectional.sort(key=lambda d: -(d["count_ab"] + d["count_ba"]))

    n_cases_with_ties = int(tie_rows["case:concept:name"].nunique())
    return TimestampTiesReport(
        label=label,
        n_tie_groups=n_tie_groups,
        n_events_in_ties=int(len(tie_rows)),
        n_cases_with_ties=n_cases_with_ties,
        share_of_cases_pct=round(100.0 * n_cases_with_ties / total_cases, 2),
        n_groups_pure_duplicates=n_pure_dup,
        n_groups_same_activity_diff_meta=n_same_act_diff_meta,
        n_groups_with_distinct_activities=n_distinct_act,
        top_activity_pairs=top_pairs,
        bidirectional_pairs=bidirectional,
        samples=samples,
    )


def run_quality_checks(
    raw_log: pd.DataFrame, description: DatasetDescription
) -> QualityIssuesReport:
    duplicates = detect_duplicates(raw_log)
    test_cases = detect_test_cases(raw_log, duplicates.dropped_event_ids)

    cleaned_all = raw_log.loc[
        (~raw_log["EventID"].isin(duplicates.dropped_event_ids))
        & (~raw_log["case:concept:name"].isin(test_cases.case_ids))
    ].reset_index(drop=True)

    incomplete_cases = detect_incomplete_cases(cleaned_all, description)
    system_accounts = detect_system_accounts(cleaned_all, description)
    ties_raw = detect_timestamp_ties(raw_log, "surowy dziennik")
    ties_cleaned = detect_timestamp_ties(
        cleaned_all, "po usunięciu duplikatów i spraw testowych"
    )

    return QualityIssuesReport(
        duplicates=duplicates,
        test_cases=test_cases,
        incomplete_cases=incomplete_cases,
        system_accounts=system_accounts,
        timestamp_ties_raw=ties_raw,
        timestamp_ties_cleaned_all=ties_cleaned,
    )