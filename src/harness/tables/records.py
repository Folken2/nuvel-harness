"""The records in what a tool returned, and how to ask for the next page of them. Pure.

APIs answer a list in a few shapes: the rows at the top, under a key, or one level further
down; a spreadsheet answers with rows of cells (``grid.py``); and they page in three ways: a token for the next page, a page number, an offset.
This reads those by the names in common use, from the answer and from the tool's own
parameters, so any server's list can be read to its end without a rule written for it.

What it can't tell, it says: ``more`` is None when nothing in the answer says whether
there is another page. A list that may be cut short is never called whole.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from .grid import Grid, Header, about, grids_of, header_of, records_of, shown

Row = dict[str, Any]

_TOKEN_ANSWERS = ("nextcursor", "nextpagetoken", "nexttoken", "nextpagecursor", "endcursor", "continuationtoken")
_TOKEN_PARAMETERS = ("cursor", "pagetoken", "nexttoken", "after", "startcursor", "nextcursor", "nextpagetoken", "continuationtoken")
# Asked with the last record's id, which no answer repeats as a token.
_LAST_ID_PARAMETERS = ("startingafter",)
_PAGE_PARAMETERS = ("page", "pagenumber", "pageno", "pageindex")
_OFFSET_PARAMETERS = ("offset", "skip", "startat", "startindex")
_SIZE_PARAMETERS = ("limit", "pagesize", "perpage", "maxresults", "top", "size")
_MORE = ("hasmore", "hasnextpage", "hasnext", "more", "istruncated", "truncated")
_TOTALS = ("total", "totalcount", "totalresults", "totalrecords", "totalitems")
_NUMBERS = ("page", "pagenumber", "currentpage", "pageindex")
_NEXT_LINKS = ("next", "nextlink", "odatanextlink", "nexturl", "nextpageurl", "nextrecordsurl")
_IDS = ("id", "key", "uuid")
# How far down an answer the records, and what says how it pages, are looked for.
_DEPTH = 4
_LAST_PAGES = ("totalpages", "pagecount", "lastpage", "numpages")


class NotRecords(ValueError):
    """The answer holds no records; the message says why, for the model."""


@dataclass(frozen=True)
class Page:
    rows: list[Row]
    # Where in the answer the rows were ("data.invoices"); empty at the top.
    where: str
    # True or False when the answer says whether there is another page, else None.
    more: Optional[bool]
    # How many records there are in all, and pages, when the answer says.
    total: Optional[int]
    last_page: Optional[int]
    # The token the next page is asked for with.
    token: Optional[str]
    # This page's own number, when the answer says: some servers count from 0.
    number: Optional[int] = None
    # The last record's own id, for a tool that takes that to ask for the next page.
    last_id: Optional[str] = None
    # For a spreadsheet's cells: the header, what was taken for it, and whether the rows
    # reach the end of the range that was read.
    header: Optional[Header] = None
    notes: tuple[str, ...] = ()
    is_full: bool = False
    # How many rows of cells the answer had, the header and blank ones with them.
    cell_rows: Optional[int] = None


def _plain(name: str) -> str:
    return re.sub(r"[^a-z]", "", name.lower())


def data_of(result: Any) -> Any:
    """What the tool said, as data: an MCP result's structured content or its text read as
    JSON, a function's ``{"result": ...}`` unwrapped. Raises ``NotRecords`` for the rest."""
    if isinstance(result, dict) and isinstance(result.get("content"), list) and not result.get("isError"):
        if isinstance(result.get("structuredContent"), dict):
            return data_of(result["structuredContent"])
        texts = [item["text"] for item in result["content"] if isinstance(item, dict) and isinstance(item.get("text"), str)]
        read = [_parsed(text) for text in texts]
        return read[0] if len(read) == 1 else read
    if isinstance(result, dict) and set(result) == {"result"}:
        return data_of(result["result"])
    return _parsed(result) if isinstance(result, str) else result


def _parsed(text: str) -> Any:
    try:
        return json.loads(text)
    except ValueError:
        raise NotRecords("The tool answered in plain text, not in records. Call it directly and read its answer.") from None


def _is_rows(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def _is_record(value: Mapping[str, Any]) -> bool:
    """Whether an object is one record, whose own lists are its details, rather than the
    envelope around a list: it has an id, and nothing beside it says how a list pages."""
    if not any(_plain(key) in _IDS or key.lower().endswith("_id") for key in value):
        return False
    pages = _paging_signs(value)
    return not any(name in pages for name in (*_TOKEN_ANSWERS, *_MORE))


def _found(data: Any) -> tuple[list[Row], str]:
    if _is_rows(data):
        return data, ""
    if not isinstance(data, dict):
        raise NotRecords("The tool's answer has no records in it. Call it directly and read its answer.")
    if _is_record(data):
        return [data], ""
    lists: list[tuple[tuple[str, ...], list[Row]]] = []
    level: list[tuple[tuple[str, ...], dict[str, Any]]] = [((), data)]
    for _ in range(_DEPTH):
        below: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        for path, value in level:
            for key, inner in value.items():
                if _is_rows(inner):
                    lists.append(((*path, key), inner))
                elif isinstance(inner, dict) and not _is_record(inner):
                    below.append(((*path, key), inner))
        level = below
    if not lists:
        return [data], ""
    where, rows = max(lists, key=lambda item: len(item[1]))
    return rows, ".".join(where)


def _signs(data: Any) -> dict[str, Any]:
    """The answer's own scalars by plain name, the outer ones first."""
    if not isinstance(data, dict):
        return {}
    signs: dict[str, Any] = {}
    for level in (data, *(value for value in data.values() if isinstance(value, dict))):
        for key, value in level.items():
            if value is None or isinstance(value, (str, int, float, bool)):
                signs.setdefault(_plain(key), value)
    return signs


def _paging_signs(data: Any) -> dict[str, Any]:
    """The scalars that say how the list pages, however deep in the answer's envelope they
    are. Never from inside a record: its own ``next`` says nothing about the list."""
    names = {*_TOKEN_ANSWERS, *_MORE, *_NEXT_LINKS}
    signs: dict[str, Any] = {}
    level: list[tuple[str, Any]] = [("", data)]
    for depth in range(_DEPTH):
        below: list[tuple[str, Any]] = []
        for own, value in level:
            if not isinstance(value, dict) or (depth and any(_plain(key) in _IDS for key in value)):
                continue
            for key, inner in value.items():
                name = _plain(key)
                if isinstance(inner, dict):
                    below.append((name, inner))
                elif inner is not None and not isinstance(inner, (str, int, float, bool)):
                    continue
                elif name in names:
                    signs.setdefault(name, inner)
                elif name in ("after", "cursor") and own in ("next", "cursors") and inner:
                    signs.setdefault("nextcursor", str(inner))
                elif name == "offset" and isinstance(inner, str) and inner and not inner.isdigit():
                    # An offset that isn't a number is a token by another name.
                    signs.setdefault("nextcursor", inner)
        level = below
    return signs


def _number(signs: Mapping[str, Any], names: tuple[str, ...]) -> Optional[int]:
    for name in names:
        value = signs.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _read_grids(grids: list[Grid], header: Optional[Header]) -> tuple[list[Row], Optional[Header], tuple[str, ...]]:
    """The records of an answer's grids, with the first page's ``header`` on a later one."""
    if header is not None and len(grids) == 1:
        return records_of(grids[0], header, following=True), header, ()
    rows: list[Row] = []
    notes: list[str] = []
    own = Header([], None, [])
    for grid in grids:
        own = header_of(grid)
        found = records_of(grid, own, named=len(grids) > 1)
        rows += found
        if found:
            label = f"{grid.range}: " if len(grids) > 1 else ""
            notes.append(f"{label}{about(grid, own)} The last record is {json.dumps(shown(found[-1]), default=str, ensure_ascii=False)}")
    return rows, own if len(grids) == 1 else None, tuple(notes)


def page_of(result: Any, header: Optional[Header] = None) -> Page:
    """One answer of a tool, read as a page of records. ``header`` is the first page's, for
    a later page of a spreadsheet, which doesn't repeat it."""
    data = data_of(result)
    grids = grids_of(data)
    notes: tuple[str, ...] = ()
    if grids:
        rows, header, notes = _read_grids(grids, header)
        where = ", ".join(grid.range for grid in grids if grid.range)
    else:
        header = None
        rows, where = _found(data)
    if rows and rows[0] is data:
        return Page(rows, where, more=False, total=None, last_page=None, token=None)
    signs, paging = _signs(data), _paging_signs(data)
    token = next((str(paging[name]) for name in _TOKEN_ANSWERS if paging.get(name)), None)
    more = next((bool(paging[name]) for name in _MORE if isinstance(paging.get(name), bool)), None)
    if more is None and any(name in paging for name in _TOKEN_ANSWERS):
        more = token is not None
    links = [paging[name] for name in _NEXT_LINKS if name in paging]
    if more is None and links:
        more = any(isinstance(link, str) and link != "" for link in links)
    total = _number(signs, _TOTALS)
    count = _number(signs, ("count",))
    if total is None and count is not None and count > len(rows):
        # Some servers count the page, others the whole list: only the second can be larger.
        total = count
    last_id = next((str(value) for key, value in rows[-1].items() if _plain(key) == "id"), None) if rows else None
    return Page(
        rows, where, more=more, total=total, last_page=_number(signs, _LAST_PAGES), token=token,
        number=_number(signs, _NUMBERS), last_id=last_id,
        header=header, notes=notes, is_full=any(grid.is_full for grid in grids),
        cell_rows=sum(len(grid.cells) for grid in grids) if grids else None,
    )


@dataclass(frozen=True)
class Paging:
    """The parameters a tool pages by, by their own names; None for the ones it lacks."""

    token: Optional[str]
    page: Optional[str]
    offset: Optional[str]
    size: Optional[str]
    # The largest page its schema allows, when it says.
    largest: Optional[int]
    # The first page's number, when its schema says.
    first_page: Optional[int] = None
    # How many records a page has when none is asked for, when the schema says.
    usual: Optional[int] = None
    # The token parameter takes the last record's id.
    by_last_id: bool = False


def paging_of(schema: Mapping[str, Any]) -> Paging:
    properties = schema.get("properties") or {}

    def named(names: tuple[str, ...]) -> Optional[str]:
        return next((own for name in names for own in properties if _plain(own) == name), None)

    size = named(_SIZE_PARAMETERS)
    page = named(_PAGE_PARAMETERS)

    def whole(name: Optional[str], *keys: str) -> Optional[int]:
        own = properties.get(name) if name else None
        values = [own.get(key) for key in keys] if isinstance(own, dict) else []
        return next((value for value in values if isinstance(value, int) and not isinstance(value, bool)), None)

    token, offset = named(_TOKEN_PARAMETERS), named(_OFFSET_PARAMETERS)
    by_last_id = token is None and named(_LAST_ID_PARAMETERS) is not None
    own = properties.get(offset) if offset else None
    if token is None and isinstance(own, dict) and own.get("type") == "string":
        # Handed back as it came, not counted up.
        token, offset = offset, None
    return Paging(
        token=named(_LAST_ID_PARAMETERS) if by_last_id else token, page=page, offset=offset, size=size,
        largest=whole(size, "maximum"), first_page=whole(page, "default", "minimum"),
        usual=whole(size, "default"), by_last_id=by_last_id,
    )
