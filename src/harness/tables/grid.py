"""A spreadsheet's cells as records. Pure.

Spreadsheet APIs answer with rows of cells, not with records: ``{"range": "Deals!A1:C90",
"values": [["Deal", "Amount"], ["Acme", 1200]]}``. This finds such grids in an answer, takes
the column names from the header row, and gives each row below it as a record with the number
it has in the sheet.

Which row is the header is read from the cells, and can be wrong for a sheet with none. So
what was taken for it is told to the model, with the last row, which is often a total.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Optional

Cells = list[list[Any]]

ROW_NUMBER = "sheet_row"
RANGE = "sheet_range"
_DEPTH = 4
# How far down the header is looked for, below a title or blank rows, and how many rows
# say how wide the table is.
_HEADER_WITHIN = 10
_WIDTH_FROM = 50
_LONGEST_SHOWN = 60
_KEYS = ("values", "rows")
_CORNER = r"\$?([A-Z]{1,3})?\$?(\d+)?"
_RANGE = re.compile(rf"(?:.*!)?{_CORNER}(?::{_CORNER})?")
_ENDS_AT_A_ROW = re.compile(r"(?:^|!)\$?[A-Z]{1,3}\$?\d*:\$?[A-Z]{1,3}\$?\d+$")
_AMOUNT = re.compile(r"[\s(+\-$€£¥]*\d[\d.,\s]*[\s)%$€£¥]*")
_YEAR = re.compile(r"(?:19|20)\d\d")


@dataclass(frozen=True)
class Grid:
    cells: Cells
    # The range in A1 notation, as the answer gives it; empty when it doesn't.
    range: str = ""
    # Where the first cell is in the sheet, counted from 1 and from 0.
    first_row: int = 1
    first_column: int = 0
    # The last row the range covers, when it says.
    last_row: Optional[int] = None

    @property
    def is_full(self) -> bool:
        """Whether there are cells in the range's last row, so there may be more below it."""
        return self.last_row is not None and self.first_row + len(self.cells) - 1 >= self.last_row


@dataclass(frozen=True)
class Header:
    names: list[str]
    # Its number in the sheet; None when no row looked like one.
    row: Optional[int]
    cells: list[Any]


def _plain(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def _is_cells(value: Any) -> bool:
    return (
        isinstance(value, list) and bool(value) and all(isinstance(row, list) for row in value)
        and not any(isinstance(cell, (list, dict)) for row in value for cell in row)
    )


def _filled(row: list[Any]) -> int:
    return sum(cell is not None and cell != "" for cell in row)


def _trimmed(cells: Cells) -> Cells:
    """Without the empty rows at the end, which some servers leave out and others pad with."""
    end = len(cells)
    while end and not _filled(cells[end - 1]):
        end -= 1
    return cells[:end]


def _column_number(letters: str) -> int:
    number = 0
    for letter in letters:
        number = number * 26 + ord(letter) - ord("A") + 1
    return number - 1


def _letters(number: int) -> str:
    out, number = "", number + 1
    while number:
        number, left = divmod(number - 1, 26)
        out = chr(ord("A") + left) + out
    return out


def _grid(cells: Any, where: str, by_column: bool) -> Grid:
    cells = cells if isinstance(cells, list) else []
    if by_column:
        longest = max(map(len, cells), default=0)
        cells = [[column[index] if index < len(column) else None for column in cells] for index in range(longest)]
    corners = _RANGE.fullmatch(where)
    first_column, first_row, _, last_row = corners.groups() if corners else (None, None, None, None)
    return Grid(
        _trimmed(cells), where, int(first_row or 1), _column_number(first_column or "A"),
        int(last_row) if last_row else None,
    )


def _ranged(value: Mapping[str, Any]) -> Optional[Grid]:
    """The grid an object is, when it says which cells it covers. One with no values is empty."""
    own = {_plain(key): inner for key, inner in value.items()}
    dimension, cells = own.get("majordimension"), own.get("values")
    where = next((text for text in (own.get("range"), own.get("address")) if isinstance(text, str)), "")
    known = isinstance(dimension, str) or (":" in where and _RANGE.fullmatch(where) is not None)
    if not known or not (cells is None or cells == [] or _is_cells(cells)) or (cells is None and dimension is None):
        return None
    return _grid(cells, where, dimension == "COLUMNS")


def _objects(data: Any, in_lists: bool) -> Iterator[dict[str, Any]]:
    """The objects of an answer, the outer ones first; those in its lists when asked for."""
    level = [data]
    for _ in range(_DEPTH):
        below: list[Any] = []
        for value in level:
            if isinstance(value, dict):
                yield value
                below += value.values()
            elif in_lists and isinstance(value, list):
                below += value
        level = below


def grids_of(data: Any) -> list[Grid]:
    """The grids an answer holds; none when it is of another kind."""
    if _is_cells(data):
        return [_grid(data, "", False)]
    found = [grid for grid in map(_ranged, _objects(data, True)) if grid is not None]
    if found:
        return found
    for value in _objects(data, False):
        own = {_plain(key): inner for key, inner in value.items()}
        if any(name in own for name in ("id", "key", "uuid")):
            # A record's own lists of numbers, such as a shape's points, are its details.
            return []
        cells = next((own[key] for key in _KEYS if _is_cells(own.get(key))), None)
        if cells is not None:
            return [_grid(cells, "", False)]
    return []


def _is_label(cell: Any) -> bool:
    """Whether a cell could name a column: text that is no amount, or a year."""
    text = str(cell).strip()
    if isinstance(cell, bool):
        return False
    return _YEAR.fullmatch(text) is not None or (isinstance(cell, str) and _AMOUNT.fullmatch(text) is None)


def header_of(grid: Grid) -> Header:
    """The first row that fills most of the table's width, when all it holds are labels."""
    width = max(map(_filled, grid.cells[:_WIDTH_FROM]), default=0)
    index = next((at for at, row in enumerate(grid.cells[:_HEADER_WITHIN]) if _filled(row) * 2 > width), None)
    row = grid.cells[index] if index is not None else []
    if index is None or not all(_is_label(cell) for cell in row if cell is not None and cell != ""):
        return Header([], None, [])
    names: list[str] = []
    taken = {ROW_NUMBER, RANGE}
    for at, cell in enumerate(row):
        name = own = str(cell).strip() if cell is not None and str(cell).strip() else f"column_{_letters(grid.first_column + at)}"
        count = 1
        while name.lower() in taken:
            count += 1
            name = f"{own}_{count}"
        taken.add(name.lower())
        names.append(name)
    return Header(names, grid.first_row + index, row)


def records_of(grid: Grid, header: Header, *, following: bool = False, named: bool = False) -> list[dict[str, Any]]:
    """The rows below the header. ``following`` is for a later page of the same sheet, whose
    first row is data unless it is the header again; ``named`` adds which range each is from."""
    skipped = 0 if header.row is None else header.row - grid.first_row + 1
    if following:
        skipped = 1 if header.cells and grid.cells[:1] == [header.cells] else 0
    out = []
    for index, row in enumerate(grid.cells[skipped:], skipped):
        if not _filled(row):
            continue
        record: dict[str, Any] = {RANGE: grid.range} if named else {}
        if grid.range:
            record[ROW_NUMBER] = grid.first_row + index
        for at in range(max(len(row), len(header.names))):
            cell = row[at] if at < len(row) else None
            name = header.names[at] if at < len(header.names) else f"column_{_letters(grid.first_column + at)}"
            record[name] = None if cell == "" else cell
        out.append(record)
    return out


def about(grid: Grid, header: Header) -> str:
    """What was taken for the header, for the model to check."""
    if header.row is None:
        return "No row looked like a header, so the columns are named by letter and the first row is a record."
    first = next((index for index, row in enumerate(grid.cells) if _filled(row)), 0) + grid.first_row
    above = f" The rows above it, from row {first}, were left out." if first < header.row else ""
    return f"Row {header.row} was read as the header.{above}"


def shown(record: Mapping[str, Any]) -> dict[str, Any]:
    """A record with its long texts cut and its empty cells left out."""
    return {
        name: value[:_LONGEST_SHOWN] if isinstance(value, str) else value
        for name, value in record.items() if value is not None
    }


def asks_to_a_row(arguments: Any) -> bool:
    """Whether a call's arguments name a range that ends at a row, such as ``A1:C100``: the
    sheet can go on below it. ``A:C`` and a sheet's name alone read to its end."""
    if isinstance(arguments, str):
        return _ENDS_AT_A_ROW.search(arguments.strip()) is not None
    if isinstance(arguments, dict):
        return any(_plain(key) == "endrow" and value is not None or asks_to_a_row(value) for key, value in arguments.items())
    return isinstance(arguments, list) and any(map(asks_to_a_row, arguments))
