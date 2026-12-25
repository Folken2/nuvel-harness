"""A spreadsheet's cells read as records: which row names the columns, where the sheet ends,
and what the model is told to check."""

from __future__ import annotations

import asyncio
from typing import Any, Optional

import pytest

from harness.tables.collect import Collected, CollectLimits, Collector
from harness.tables.database import Database, Table
from harness.tables.records import page_of, paging_of

DEALS = [["Deal", "Amount", "Stage"], ["Acme", 1200, "won"], ["Birch", 800.5, "open"], ["Cedar", 40]]
RECORDS = [
    {"sheet_row": 2, "Deal": "Acme", "Amount": 1200, "Stage": "won"},
    {"sheet_row": 3, "Deal": "Birch", "Amount": 800.5, "Stage": "open"},
    {"sheet_row": 4, "Deal": "Cedar", "Amount": 40, "Stage": None},
]


def _range(cells: Any, where: str = "Deals!A1:C1000", **own: Any) -> dict[str, Any]:
    return {"range": where, "majorDimension": "ROWS", "values": cells, **own}


def _collect(answer: Any, arguments: dict[str, Any], *names: str) -> tuple[Collected, list[dict]]:
    asked: list[dict] = []

    async def call(args: dict[str, Any]) -> Any:
        asked.append(args)
        return answer(args) if callable(answer) else answer

    schema = {"properties": {name: {} for name in names}}
    return asyncio.run(Collector(call, paging_of(schema), CollectLimits()).all_of(arguments)), asked


@pytest.mark.parametrize(
    "answer",
    [
        _range(DEALS),
        {"spreadsheetId": "x", "valueRanges": [_range(DEALS)]},
        {"response_data": {"spreadsheet_id": "x", "valueRanges": [_range(DEALS)]}, "message": "ok"},
        {"range": "Deals!A1:C4", "majorDimension": "COLUMNS", "values": [["Deal", "Acme", "Birch", "Cedar"], ["Amount", 1200, 800.5, 40], ["Stage", "won", "open"]]},
        # Padded to the range's size with empty texts, with the cells' formats beside them.
        {"id": "r1", "address": "Deals!A1:C6", "numberFormat": [["General"] * 3] * 6, "text": [["a"] * 3] * 6,
         "values": [*DEALS[:3], ["Cedar", 40, ""], ["", "", ""], ["", "", ""]]},
    ],
)
def test_a_sheets_rows_are_records_under_its_header_in_whatever_the_cells_come(answer: Any):
    assert page_of(answer).rows == RECORDS


@pytest.mark.parametrize("answer", [DEALS, {"spreadsheet_id": "x", "values": DEALS}, {"data": {"rows": DEALS}}])
def test_cells_that_do_not_say_where_they_are_have_no_row_number(answer: Any):
    assert page_of(answer).rows == [{key: value for key, value in row.items() if key != "sheet_row"} for row in RECORDS]


def test_the_header_is_found_below_a_title_and_the_model_is_told_which_row_it_was():
    page = page_of(_range([["Pipeline 2026"], [], *DEALS, ["Total", 2040.5]], "Deals!B3:D90"))
    assert [row["sheet_row"] for row in page.rows] == [6, 7, 8, 9]
    assert page.rows[0]["Deal"] == "Acme"
    assert "Row 5 was read as the header" in page.notes[0]
    assert "from row 3, were left out" in page.notes[0]
    assert '"Total"' in page.notes[0]


def test_a_sheet_with_no_header_loses_no_row():
    page = page_of(_range([["Acme", 1200], ["Birch", 800]], "Deals!C1:D9"))
    assert page.rows == [{"sheet_row": 1, "column_C": "Acme", "column_D": 1200}, {"sheet_row": 2, "column_C": "Birch", "column_D": 800}]
    assert "No row looked like a header" in page.notes[0]


@pytest.mark.parametrize("amount", ["$1,200.50", "1.200,50 €", "(300)", "12%", "-4"])
def test_a_formatted_amount_is_no_column_name(amount: str):
    assert len(page_of(_range([["Acme", amount], ["Birch", amount]])).rows) == 2


def test_years_name_columns():
    assert page_of(_range([["Region", 2025, "2026"], ["North", 4, 5]])).rows == [{"sheet_row": 2, "Region": "North", "2025": 4, "2026": 5}]


def test_columns_with_no_name_or_the_same_one_are_kept_apart():
    rows = page_of(_range([["Name", "", "name", "sheet_row"], ["a", "b", "c", "d", "e"]])).rows
    assert rows == [{"sheet_row": 2, "Name": "a", "column_B": "b", "name_2": "c", "sheet_row_2": "d", "column_E": "e"}]


def test_an_empty_sheet_has_no_records():
    assert page_of({"valueRanges": [{"range": "Deals!A1:Z1000", "majorDimension": "ROWS"}]}).rows == []


def test_several_ranges_say_which_each_record_is_from():
    page = page_of({"valueRanges": [_range(DEALS[:2], "May!A1:C9"), _range([["Deal", "Amount"], ["Dune", 7]], "June!A1:B9")]})
    assert [(row["sheet_range"], row["Deal"]) for row in page.rows] == [("May!A1:C9", "Acme"), ("June!A1:B9", "Dune")]
    assert [note.split(":")[0] for note in page.notes] == ["May!A1", "June!A1"]


@pytest.mark.parametrize(
    "answer",
    [
        {"id": 7, "values": [[1, 2], [3, 4]]},
        {"shapes": [{"id": 7, "values": [[1, 2], [3, 4]]}]},
        {"value": [{"index": 0, "values": [["Acme", 5]]}, {"index": 1, "values": [["Birch", 6]]}]},
    ],
)
def test_lists_inside_a_record_are_its_details_not_a_sheet(answer: dict):
    assert "values" in page_of(answer).rows[0]


@pytest.mark.parametrize(
    ("arguments", "whole"),
    [
        ({"ranges": ["Deals!A1:C4"]}, False),
        ({"range": "Deals!A:C", "end_row": 4}, False),
        ({"ranges": ["Deals!A:C"]}, True),
        ({"ranges": ["Deals"]}, True),
        ({}, True),
        # Its last row is empty, so nothing was left below.
        ({"ranges": ["Deals!A1:C5"]}, True),
    ],
)
def test_a_full_range_that_was_asked_to_end_at_a_row_is_not_called_whole(arguments: dict, whole: bool):
    ends = 5 if "Deals!A1:C5" in arguments.get("ranges", []) else 4
    collected, _ = _collect({"valueRanges": [_range(DEALS, f"Deals!A1:C{ends}")]}, arguments, "ranges", "range", "end_row")
    assert (collected.cut is None) is whole
    assert whole or "A:F" in (collected.cut or "")


def _token(start: int, step: int, cells: list) -> Optional[str]:
    return str(start + step) if start + step < len(cells) else None


@pytest.mark.parametrize("header_again", [False, True])
def test_later_pages_go_under_the_first_pages_header(header_again: bool):
    cells = [["Deal", "Amount"], *([f"D{index}", f"note {index}"] for index in range(9))]

    def answer(args: dict[str, Any]) -> dict[str, Any]:
        start = int(args.get("page_token", 0))
        again = cells[:1] if header_again and start else []
        return {"values": [*again, *cells[start : start + 4]], "next_page_token": _token(start, 4, cells)}

    collected, asked = _collect(answer, {}, "page_token")
    assert [row["Deal"] for row in collected.rows] == [f"D{index}" for index in range(9)]
    assert (len(asked), collected.cut) == (3, None)


def test_an_offset_counts_the_header_row_too():
    cells = [["Deal", "Amount"], *([f"D{index}", index] for index in range(9))]
    collected, _ = _collect(lambda a: {"values": cells[a.get("offset", 0) : a.get("offset", 0) + 4]}, {}, "offset")
    assert [row["Deal"] for row in collected.rows] == [f"D{index}" for index in range(9)]


def test_a_sheet_is_added_up_in_sql():
    database = Database()
    database.put(Table("deals", page_of(_range(DEALS)).rows))
    assert database.query("SELECT sum(Amount) FROM deals WHERE sheet_row > 2", max_rows=5, seconds=1)[1] == [[840.5]]
