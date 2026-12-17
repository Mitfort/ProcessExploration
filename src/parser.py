from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any, Iterator

os.environ.setdefault("PM4PY_SHOW_PROGRESS_BAR", "False")
import pm4py  # noqa: E402

from models import (  # noqa: E402
    ACTIVITY_CODE_RE,
    ALLOWED_JSON_KEYS,
    POSITIVE_INT_RE,
    REQUIRED_CASE_COLUMNS,
    REQUIRED_EVENT_COLUMNS,
    REQUIRED_JSON_KEYS,
    TIMESTAMP_RE,
    ActivitySpec,
    CaseRecord,
    DatasetDescription,
    DatasetValidationError,
    Event,
    LoadedDataset,
)


def _no_duplicate_keys_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    obj: dict[str, Any] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"powtórzony klucz JSON {key!r}")
        obj[key] = value
    return obj


def _parse_utc_timestamp(raw: Any, location: str) -> datetime:
    if not isinstance(raw, str):
        raise DatasetValidationError(
            f"{location}: znacznik czasu musi być napisem w formacie RRRR-MM-DD GG:MM:SS, otrzymano {type(raw).__name__}"
        )
    if not TIMESTAMP_RE.fullmatch(raw):
        raise DatasetValidationError(
            f"{location}: niepoprawny format znacznika czasu {raw!r} (oczekiwano RRRR-MM-DD GG:MM:SS)"
        )
    try:
        return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    except ValueError as exc:
        raise DatasetValidationError(
            f"{location}: nieistniejąca data/godzina {raw!r} ({exc})"
        ) from exc


def _validate_string_list(
    raw: Any,
    json_path: str,
    *,
    allow_empty: bool,
    allowed_values: set[str] | None = None,
    allowed_label: str = "dozwolonych wartości",
) -> tuple[str, ...]:
    if not isinstance(raw, list):
        raise DatasetValidationError(f"{json_path}: oczekiwano listy napisów")
    if not allow_empty and len(raw) == 0:
        raise DatasetValidationError(f"{json_path}: lista nie może być pusta")

    seen: set[str] = set()
    result: list[str] = []
    for idx, item in enumerate(raw):
        item_path = f"{json_path}[{idx}]"
        if not isinstance(item, str) or item.strip() == "":
            raise DatasetValidationError(
                f"{item_path}: oczekiwano niepustego napisu, otrzymano {item!r}"
            )
        if item in seen:
            raise DatasetValidationError(f"{item_path}: powtórzona wartość {item!r}")
        if allowed_values is not None and item not in allowed_values:
            raise DatasetValidationError(
                f"{item_path}: wartość {item!r} spoza listy {allowed_label}"
            )
        seen.add(item)
        result.append(item)
    return tuple(result)


def parse_description(path: Path) -> DatasetDescription:
    if not path.is_file():
        raise DatasetValidationError(f"{path}: brak pliku opis.json")

    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise DatasetValidationError(f"{path}: błąd odczytu UTF-8 ({exc})") from exc

    try:
        data = json.loads(raw_text, object_pairs_hook=_no_duplicate_keys_hook)
    except json.JSONDecodeError as exc:
        raise DatasetValidationError(
            f"{path.name}, linia {exc.lineno}, kolumna {exc.colno}: niepoprawny JSON ({exc.msg})"
        ) from exc
    except ValueError as exc:
        raise DatasetValidationError(f"{path.name}, $: {exc}") from exc

    if not isinstance(data, dict):
        raise DatasetValidationError(f"{path.name}, $: główny element JSON musi być obiektem")

    keys = set(data.keys())
    unknown = sorted(keys - ALLOWED_JSON_KEYS)
    if unknown:
        raise DatasetValidationError(
            f"{path.name}, $.{unknown[0]}: niedozwolone pole (wszystkie nieznane: {unknown})"
        )
    missing = sorted(REQUIRED_JSON_KEYS - keys)
    if missing:
        raise DatasetValidationError(
            f"{path.name}, $: brak wymaganych pól: {missing}"
        )

    export_time = _parse_utc_timestamp(data["export_time"], f"{path.name}, $.export_time")

    raw_activities = data["activities"]
    if not isinstance(raw_activities, list) or len(raw_activities) == 0:
        raise DatasetValidationError(f"{path.name}, $.activities: oczekiwano niepustej listy obiektów")

    activities: list[ActivitySpec] = []
    seen_codes: set[str] = set()
    seen_names: set[str] = set()
    expected_act_keys = {"code", "name"}

    for idx, entry in enumerate(raw_activities):
        entry_path = f"{path.name}, $.activities[{idx}]"
        if not isinstance(entry, dict):
            raise DatasetValidationError(f"{entry_path}: oczekiwano obiektu z polami 'code' i 'name'")
        entry_keys = set(entry.keys())
        entry_unknown = sorted(entry_keys - expected_act_keys)
        if entry_unknown:
            raise DatasetValidationError(f"{entry_path}.{entry_unknown[0]}: nieznane pole")
        entry_missing = sorted(expected_act_keys - entry_keys)
        if entry_missing:
            raise DatasetValidationError(f"{entry_path}: brak wymaganych pól: {entry_missing}")

        code = entry["code"]
        name = entry["name"]

        if not isinstance(code, str) or not ACTIVITY_CODE_RE.fullmatch(code):
            raise DatasetValidationError(
                f"{entry_path}.code: niepoprawny kod czynności {code!r}"
            )
        if code in seen_codes:
            raise DatasetValidationError(
                f"{entry_path}.code: powtórzony kod czynności {code!r}"
            )
        if not isinstance(name, str) or name.strip() == "":
            raise DatasetValidationError(
                f"{entry_path}.name: niepoprawna (pusta) nazwa czynności {name!r}"
            )
        if name in seen_names:
            raise DatasetValidationError(
                f"{entry_path}.name: powtórzona nazwa czynności {name!r}"
            )

        seen_codes.add(code)
        seen_names.add(name)
        activities.append(ActivitySpec(code=code, name=name))

    start_activities = _validate_string_list(
        data["start_activities"],
        f"{path.name}, $.start_activities",
        allow_empty=False,
        allowed_values=seen_names,
        allowed_label="activities",
    )
    end_activities = _validate_string_list(
        data["end_activities"],
        f"{path.name}, $.end_activities",
        allow_empty=False,
        allowed_values=seen_names,
        allowed_label="activities",
    )
    channels = _validate_string_list(
        data["channels"], f"{path.name}, $.channels", allow_empty=False
    )
    departments = _validate_string_list(
        data["departments"], f"{path.name}, $.departments", allow_empty=False
    )
    system_accounts = _validate_string_list(
        data["system_accounts"], f"{path.name}, $.system_accounts", allow_empty=True
    )

    return DatasetDescription(
        export_time=export_time,
        activities=tuple(activities),
        start_activities=start_activities,
        end_activities=end_activities,
        channels=frozenset(channels),
        departments=frozenset(departments),
        system_accounts=frozenset(system_accounts),
    )


def _iter_validated_csv_rows(
    path: Path, required_columns: frozenset[str]
) -> Iterator[tuple[int, dict[str, str], dict[str, int]]]:
    if not path.is_file():
        raise DatasetValidationError(f"{path}: brak pliku")

    try:
        fh = path.open("r", encoding="utf-8", newline="")
    except OSError as exc:
        raise DatasetValidationError(f"{path}: nie można otworzyć pliku ({exc})") from exc

    with fh:
        try:
            reader = csv.reader(fh)
            header = next(reader, None)
            if header is None:
                raise DatasetValidationError(f"{path.name}, linia 1: plik jest pusty (brak nagłówka)")

            col_index: dict[str, int] = {}
            for idx, col in enumerate(header, start=1):
                if col == "" or col.strip() == "":
                    raise DatasetValidationError(
                        f"{path.name}, linia 1, kolumna {idx}: pusta nazwa kolumny"
                    )
                if col in col_index:
                    raise DatasetValidationError(
                        f"{path.name}, linia 1, kolumna {idx} ({col}): powtórzona kolumna"
                    )
                col_index[col] = idx

            header_set = set(header)
            unknown = sorted(header_set - required_columns)
            if unknown:
                bad_col = unknown[0]
                raise DatasetValidationError(
                    f"{path.name}, linia 1, kolumna {col_index[bad_col]} ({bad_col}): nieznana kolumna"
                )
            missing = sorted(required_columns - header_set)
            if missing:
                raise DatasetValidationError(
                    f"{path.name}, linia 1: brak wymaganych kolumn: {missing}"
                )

            expected_len = len(header)
            for row in reader:
                line_num = reader.line_num
                if len(row) != expected_len:
                    raise DatasetValidationError(
                        f"{path.name}, linia {line_num}: zła liczba pól w wierszu "
                        f"(otrzymano {len(row)}, oczekiwano {expected_len})"
                    )
                record: dict[str, str] = {}
                for col_idx, (col_name, value) in enumerate(zip(header, row), start=1):
                    if value.strip() == "":
                        raise DatasetValidationError(
                            f"{path.name}, linia {line_num}, kolumna {col_idx} ({col_name}): brak wartości"
                        )
                    record[col_name] = value
                yield line_num, record, col_index
        except (UnicodeDecodeError, csv.Error) as exc:
            raise DatasetValidationError(f"{path.name}: błąd parsowania CSV ({exc})") from exc


def parse_cases(
    path: Path, description: DatasetDescription
) -> tuple[tuple[CaseRecord, ...], dict[str, int]]:
    cases: list[CaseRecord] = []
    case_lines: dict[str, int] = {}

    for line_num, row, col_idx in _iter_validated_csv_rows(path, REQUIRED_CASE_COLUMNS):
        case_id = row["CaseID"]
        if case_id in case_lines:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['CaseID']} (CaseID): "
                f"powtórzona sprawa {case_id!r} (wcześniej linia {case_lines[case_id]})"
            )

        channel = row["Channel"]
        if channel not in description.channels:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['Channel']} (Channel): "
                f"nieznany kanał {channel!r}"
            )

        department = row["Department"]
        if department not in description.departments:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['Department']} (Department): "
                f"nieznany dział {department!r}"
            )

        deadline = _parse_utc_timestamp(
            row["Deadline"],
            f"{path.name}, linia {line_num}, kolumna {col_idx['Deadline']} (Deadline)",
        )

        case_lines[case_id] = line_num
        cases.append(
            CaseRecord(
                case_id=case_id,
                channel=channel,
                department=department,
                responsible=row["Responsible"],
                deadline=deadline,
            )
        )

    if not cases:
        raise DatasetValidationError(f"{path.name}: brak spraw w pliku")

    return tuple(cases), case_lines


def parse_events(
    path: Path, description: DatasetDescription, known_case_ids: set[str]
) -> tuple[tuple[Event, ...], set[str]]:
    events: list[Event] = []
    seen_event_ids: dict[int, int] = {}
    cases_with_events: set[str] = set()

    for line_num, row, col_idx in _iter_validated_csv_rows(path, REQUIRED_EVENT_COLUMNS):
        raw_event_id = row["EventID"]
        if not POSITIVE_INT_RE.fullmatch(raw_event_id):
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['EventID']} (EventID): "
                f"EventID musi być dodatnią liczbą całkowitą, otrzymano {raw_event_id!r}"
            )
        event_id = int(raw_event_id)
        if event_id <= 0:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['EventID']} (EventID): "
                f"EventID musi być > 0, otrzymano {event_id}"
            )
        if event_id in seen_event_ids:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['EventID']} (EventID): "
                f"powtórzony EventID {event_id} (wcześniej linia {seen_event_ids[event_id]})"
            )

        case_id = row["CaseID"]
        if case_id not in known_case_ids:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['CaseID']} (CaseID): "
                f"zdarzenie dotyczy sprawy {case_id!r}, której nie ma w sprawy.csv"
            )

        activity = row["Activity"]
        if activity not in description.name_to_code:
            raise DatasetValidationError(
                f"{path.name}, linia {line_num}, kolumna {col_idx['Activity']} (Activity): "
                f"nieznana czynność {activity!r}"
            )

        ts_loc = f"{path.name}, linia {line_num}, kolumna {col_idx['Timestamp']} (Timestamp)"
        timestamp = _parse_utc_timestamp(row["Timestamp"], ts_loc)
        if timestamp > description.export_time:
            raise DatasetValidationError(
                f"{ts_loc}: zdarzenie ({row['Timestamp']}) jest późniejsze niż export_time "
                f"({description.export_time.strftime('%Y-%m-%d %H:%M:%S')})"
            )

        seen_event_ids[event_id] = line_num
        cases_with_events.add(case_id)
        events.append(
            Event(
                event_id=event_id,
                case_id=case_id,
                activity=activity,
                timestamp=timestamp,
                resource=row["Resource"],
                group=row["Group"],
            )
        )

    if not events:
        raise DatasetValidationError(f"{path.name}: brak zdarzeń w pliku")

    return tuple(events), cases_with_events


def parse_normative_model(
    path: Path, description: DatasetDescription
) -> tuple[Any, Any, Any]:
    if not path.is_file():
        raise DatasetValidationError(f"{path}: brak pliku model_normatywny.pnml")

    try:
        net, im, fm = pm4py.read_pnml(str(path))
    except Exception as exc:
        raise DatasetValidationError(f"{path.name}: błąd wczytywania PNML ({exc})") from exc

    for transition in net.transitions:
        if transition.label is not None and transition.label not in description.name_to_code:
            raise DatasetValidationError(
                f"{path.name}, przejście {transition.name!r}: nieznana etykieta czynności "
                f"{transition.label!r}"
            )

    return net, im, fm


def load_dataset(dataset_dir: str | Path) -> LoadedDataset:
    directory = Path(dataset_dir)
    if not directory.is_dir():
        raise DatasetValidationError(f"{directory}: katalog zestawu nie istnieje")

    description = parse_description(directory / "opis.json")
    cases, case_lines = parse_cases(directory / "sprawy.csv", description)
    events, cases_with_events = parse_events(
        directory / "zdarzenia.csv", description, set(case_lines.keys())
    )

    cases_without_events = sorted(set(case_lines.keys()) - cases_with_events)
    if cases_without_events:
        sample = cases_without_events[0]
        raise DatasetValidationError(
            f"sprawy.csv, linia {case_lines[sample]}, kolumna CaseID: "
            f"sprawa {sample!r} nie ma żadnego zdarzenia w zdarzenia.csv "
            f"(łącznie pustych spraw: {len(cases_without_events)})"
        )

    norm_net, norm_im, norm_fm = parse_normative_model(
        directory / "model_normatywny.pnml", description
    )

    return LoadedDataset(
        directory=directory,
        description=description,
        events=events,
        cases=cases,
        norm_net=norm_net,
        norm_im=norm_im,
        norm_fm=norm_fm,
    )