from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
import re
from typing import Any

# Dozwolone i wymagane klucze w opis.json (meta jest ignorowane)
REQUIRED_JSON_KEYS: frozenset[str] = frozenset(
    {
        "export_time",
        "activities",
        "start_activities",
        "end_activities",
        "channels",
        "departments",
        "system_accounts",
    }
)
ALLOWED_JSON_KEYS: frozenset[str] = REQUIRED_JSON_KEYS | {"meta"}

REQUIRED_EVENT_COLUMNS: frozenset[str] = frozenset(
    {"EventID", "CaseID", "Activity", "Timestamp", "Resource", "Group"}
)
REQUIRED_CASE_COLUMNS: frozenset[str] = frozenset(
    {"CaseID", "Channel", "Department", "Responsible", "Deadline"}
)

ACTIVITY_CODE_RE = re.compile(r"[A-Z][A-Z0-9]*(?:-[0-9]+)?")
TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}")
POSITIVE_INT_RE = re.compile(r"[0-9]+")


class DatasetValidationError(ValueError):
    """Wyjątek zgłaszany przy błędach składniowych lub logicznych w plikach zestawu."""


@dataclass(frozen=True)
class ActivitySpec:
    code: str
    name: str


@dataclass(frozen=True)
class DatasetDescription:
    export_time: datetime
    activities: tuple[ActivitySpec, ...]
    start_activities: tuple[str, ...]
    end_activities: tuple[str, ...]
    channels: frozenset[str]
    departments: frozenset[str]
    system_accounts: frozenset[str]
    name_to_code: dict[str, str] = field(init=False)
    code_to_name: dict[str, str] = field(init=False)
    start_activity_codes: frozenset[str] = field(init=False)
    end_activity_codes: frozenset[str] = field(init=False)

    def __post_init__(self) -> None:
        name_to_code = {a.name: a.code for a in self.activities}
        code_to_name = {a.code: a.name for a in self.activities}
        object.__setattr__(self, "name_to_code", name_to_code)
        object.__setattr__(self, "code_to_name", code_to_name)
        object.__setattr__(
            self,
            "start_activity_codes",
            frozenset(name_to_code[n] for n in self.start_activities),
        )
        object.__setattr__(
            self,
            "end_activity_codes",
            frozenset(name_to_code[n] for n in self.end_activities),
        )


@dataclass(frozen=True)
class Event:
    event_id: int
    case_id: str
    activity: str  # pełna nazwa czynności
    timestamp: datetime  # UTC
    resource: str
    group: str


@dataclass(frozen=True)
class CaseRecord:
    case_id: str
    channel: str
    department: str
    responsible: str
    deadline: datetime  # UTC


@dataclass(frozen=True)
class LoadedDataset:
    directory: Path
    description: DatasetDescription
    events: tuple[Event, ...]
    cases: tuple[CaseRecord, ...]
    norm_net: Any
    norm_im: Any
    norm_fm: Any