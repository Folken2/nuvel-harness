"""The records in what a tool returned, and how to ask for the next page of them. Pure.

APIs answer a list in a few shapes: the rows at the top, under a key, or one level further
down; and they page in three ways: a token for the next page, a page number, an offset.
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

Row = dict[str, Any]

_TOKEN_ANSWERS = ("nextcursor", "nextpagetoken", "nexttoken", "nextpagecursor", "endcursor", "continuationtoken")
_TOKEN_PARAMETERS = ("cursor", "pagetoken", "nexttoken", "after", "startingafter", "nextcursor", "nextpagetoken", "continuationtoken")
_PAGE_PARAMETERS = ("page", "pagenumber", "pageno", "pageindex")
_OFFSET_PARAMETERS = ("offset", "skip", "startat", "startindex")
_SIZE_PARAMETERS = ("limit", "pagesize", "perpage", "maxresults", "top", "size")
_MORE = ("hasmore", "hasnextpage", "hasnext", "more", "istruncated", "truncated")
_TOTALS = ("total", "totalcount", "totalresults", "totalrecords", "totalitems")
_NUMBERS = ("page", "pagenumber", "currentpage", "pageindex")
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
    envelope around a list: it has an id."""
    return any(_plain(key) in ("id", "key", "uuid") or key.lower().endswith("_id") for key in value)


def _found(data: Any) -> tuple[list[Row], str]:
    if _is_rows(data):
        return data, ""
    if not isinstance(data, dict):
        raise NotRecords("The tool's answer has no records in it. Call it directly and read its answer.")
    if _is_record(data):
        return [data], ""
    lists = [((key,), value) for key, value in data.items() if _is_rows(value)]
    for key, value in data.items():
        if isinstance(value, dict) and not _is_record(value):
            lists += [((key, inner), rows) for inner, rows in value.items() if _is_rows(rows)]
    if not lists:
        return [data], ""
    path, rows = max(lists, key=lambda item: len(item[1]))
    return rows, ".".join(path)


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


def _number(signs: Mapping[str, Any], names: tuple[str, ...]) -> Optional[int]:
    for name in names:
        value = signs.get(name)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def page_of(result: Any) -> Page:
    """One answer of a tool, read as a page of records."""
    data = data_of(result)
    rows, where = _found(data)
    if rows and rows[0] is data:
        return Page(rows, where, more=False, total=None, last_page=None, token=None)
    signs = _signs(data)
    token = next((str(signs[name]) for name in _TOKEN_ANSWERS if signs.get(name)), None)
    more = next((bool(signs[name]) for name in _MORE if isinstance(signs.get(name), bool)), None)
    if more is None and any(name in signs for name in _TOKEN_ANSWERS):
        more = token is not None
    total = _number(signs, _TOTALS)
    count = _number(signs, ("count",))
    if total is None and count is not None and count > len(rows):
        # Some servers count the page, others the whole list: only the second can be larger.
        total = count
    return Page(rows, where, more=more, total=total, last_page=_number(signs, _LAST_PAGES), token=token, number=_number(signs, _NUMBERS))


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

    return Paging(
        token=named(_TOKEN_PARAMETERS), page=page, offset=named(_OFFSET_PARAMETERS), size=size,
        largest=whole(size, "maximum"), first_page=whole(page, "default", "minimum"),
    )
