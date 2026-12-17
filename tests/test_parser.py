from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from models import DatasetValidationError
from parser import load_dataset

MINIMAL_PNML = """<?xml version='1.0' encoding='UTF-8'?>
<pnml>
  <net id="net1" type="http://www.pnml.org/version-2009/grammar/pnmlcoremodel">
    <page id="n0">
      <place id="p0">
        <name><text>start</text></name>
        <initialMarking><text>1</text></initialMarking>
      </place>
      <place id="p1">
        <name><text>end</text></name>
      </place>
      <transition id="t1">
        <name><text>Confirmation of receipt</text></name>
      </transition>
      <transition id="t2">
        <name><text>T05 Print and send confirmation of receipt</text></name>
      </transition>
      <arc id="a1" source="p0" target="t1"/>
      <arc id="a2" source="t1" target="p1"/>
    </page>
    <finalmarkings>
      <marking>
        <place idref="p1"><text>1</text></place>
      </marking>
    </finalmarkings>
  </net>
</pnml>
"""


def _valid_opis() -> dict:
    return {
        "meta": {"name": "Test"},
        "export_time": "2023-05-01 12:00:00",
        "activities": [
            {"code": "CR", "name": "Confirmation of receipt"},
            {"code": "T05", "name": "T05 Print and send confirmation of receipt"},
            {"code": "T07-1", "name": "T07-1 Draft intern advice aspect 1"},
        ],
        "start_activities": ["Confirmation of receipt"],
        "end_activities": ["T05 Print and send confirmation of receipt"],
        "channels": ["Internet", "Desk"],
        "departments": ["General", "Experts"],
        "system_accounts": ["admin1"],
    }


def _write_valid_dataset(root: Path) -> None:
    (root / "opis.json").write_text(json.dumps(_valid_opis()), encoding="utf-8")
    (root / "sprawy.csv").write_text(
        "CaseID,Channel,Department,Responsible,Deadline\n"
        "S1,Internet,General,U1,2023-06-01 00:00:00\n",
        encoding="utf-8",
    )
    (root / "zdarzenia.csv").write_text(
        "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
        "10,S1,Confirmation of receipt,2023-04-01 10:00:00,U1,EMPTY\n"
        "11,S1,T05 Print and send confirmation of receipt,2023-04-01 10:00:00,admin1,Group 1\n",
        encoding="utf-8",
    )
    (root / "model_normatywny.pnml").write_text(MINIMAL_PNML, encoding="utf-8")


class TestDatasetParser(unittest.TestCase):
    def _assert_fails(self, mutate_fn, expected_fragment: str) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_valid_dataset(root)
            mutate_fn(root)
            with self.assertRaises(DatasetValidationError) as ctx:
                load_dataset(root)
            self.assertIn(expected_fragment, str(ctx.exception))

    def test_valid_dataset_and_empty_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_valid_dataset(root)
            ds = load_dataset(root)
            self.assertEqual(len(ds.cases), 1)
            self.assertEqual(len(ds.events), 2)
            self.assertEqual(ds.events[0].group, "EMPTY")

    def test_reordered_csv_columns_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_valid_dataset(root)
            (root / "sprawy.csv").write_text(
                "Deadline,Responsible,Department,Channel,CaseID\n"
                "2023-06-01 00:00:00,U1,General,Desk,S1\n",
                encoding="utf-8",
            )
            (root / "zdarzenia.csv").write_text(
                "Group,Resource,Timestamp,Activity,CaseID,EventID\n"
                "Group 1,U1,2023-04-01 10:00:00,Confirmation of receipt,S1,1\n",
                encoding="utf-8",
            )
            ds = load_dataset(root)
            self.assertEqual(ds.cases[0].channel, "Desk")

    def test_invalid_json_syntax(self) -> None:
        self._assert_fails(
            lambda r: (r / "opis.json").write_text("{bad json", encoding="utf-8"),
            "linia 1",
        )

    def test_duplicate_json_key(self) -> None:
        self._assert_fails(
            lambda r: (r / "opis.json").write_text('{"a": 1, "a": 2}', encoding="utf-8"),
            "powtórzony klucz",
        )

    def test_unknown_json_field(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            d["extra"] = 123
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "$.extra")

    def test_missing_json_field(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            del d["channels"]
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "channels")

    def test_invalid_activity_code(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            d["activities"][0]["code"] = "t01-bad"
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "$.activities[0].code")

    def test_duplicate_activity_code(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            d["activities"][1]["code"] = "CR"
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "$.activities[1].code")

    def test_duplicate_activity_name(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            d["activities"][1]["name"] = "Confirmation of receipt"
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "$.activities[1].name")

    def test_unknown_end_activity(self) -> None:
        def mut(r: Path) -> None:
            d = _valid_opis()
            d["end_activities"] = ["Nieznana czynność"]
            (r / "opis.json").write_text(json.dumps(d), encoding="utf-8")

        self._assert_fails(mut, "$.end_activities[0]")

    def test_csv_missing_column(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible\nS1,Internet,General,U1\n",
                encoding="utf-8",
            ),
            "Deadline",
        )

    def test_csv_unknown_column(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline,Foo\n"
                "S1,Internet,General,U1,2023-06-01 00:00:00,bar\n",
                encoding="utf-8",
            ),
            "kolumna 6 (Foo)",
        )

    def test_csv_duplicate_column(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline,Channel\n"
                "S1,Internet,General,U1,2023-06-01 00:00:00,Desk\n",
                encoding="utf-8",
            ),
            "powtórzona kolumna",
        )

    def test_csv_wrong_field_count(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S1,Confirmation of receipt,2023-04-01 10:00:00,U1\n",
                encoding="utf-8",
            ),
            "linia 2",
        )

    def test_csv_missing_value(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S1,Confirmation of receipt,2023-04-01 10:00:00, ,Group 1\n",
                encoding="utf-8",
            ),
            "kolumna 5 (Resource)",
        )

    def test_invalid_timestamp(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S1,Confirmation of receipt,2023-02-30 10:00:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "nieistniejąca data/godzina",
        )

    def test_event_after_export(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S1,Confirmation of receipt,2023-05-02 00:00:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "późniejsze niż export_time",
        )

    def test_invalid_event_id(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "0,S1,Confirmation of receipt,2023-04-01 10:00:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "EventID musi być > 0",
        )

    def test_duplicate_event_id(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "7,S1,Confirmation of receipt,2023-04-01 10:00:00,U1,Group 1\n"
                "7,S1,T05 Print and send confirmation of receipt,2023-04-01 10:01:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "powtórzony EventID 7",
        )

    def test_unknown_activity(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S1,Unknown task,2023-04-01 10:00:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "nieznana czynność",
        )

    def test_event_for_unknown_case(self) -> None:
        self._assert_fails(
            lambda r: (r / "zdarzenia.csv").write_text(
                "EventID,CaseID,Activity,Timestamp,Resource,Group\n"
                "1,S999,Confirmation of receipt,2023-04-01 10:00:00,U1,Group 1\n",
                encoding="utf-8",
            ),
            "S999",
        )

    def test_case_without_events(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline\n"
                "S1,Internet,General,U1,2023-06-01 00:00:00\n"
                "S2,Desk,General,U1,2023-06-01 00:00:00\n",
                encoding="utf-8",
            ),
            "S2",
        )

    def test_duplicate_case(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline\n"
                "S1,Internet,General,U1,2023-06-01 00:00:00\n"
                "S1,Desk,General,U2,2023-06-02 00:00:00\n",
                encoding="utf-8",
            ),
            "powtórzona sprawa",
        )

    def test_unknown_channel(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline\n"
                "S1,Fax,General,U1,2023-06-01 00:00:00\n",
                encoding="utf-8",
            ),
            "nieznany kanał",
        )

    def test_unknown_department(self) -> None:
        self._assert_fails(
            lambda r: (r / "sprawy.csv").write_text(
                "CaseID,Channel,Department,Responsible,Deadline\n"
                "S1,Internet,Secret,U1,2023-06-01 00:00:00\n",
                encoding="utf-8",
            ),
            "nieznany dział",
        )

    def test_pnml_unknown_transition_label(self) -> None:
        self._assert_fails(
            lambda r: (r / "model_normatywny.pnml").write_text(
                MINIMAL_PNML.replace("Confirmation of receipt", "Bad label"),
                encoding="utf-8",
            ),
            "nieznana etykieta czynności",
        )


if __name__ == "__main__":
    unittest.main()