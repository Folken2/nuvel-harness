"""Puts the numbers a tool result's sources got at the start of the result, in place, so
the model reads which number to cite and a cut of a long result keeps them."""

from __future__ import annotations

from typing import Any, Sequence

from .record import Source

CITE_KEY = "cite"


def cite_entry(source: Source) -> dict[str, Any]:
    entry: dict[str, Any] = {"n": source.id, "title": source.title}
    if source.page is not None:
        entry["page"] = source.page
    return entry


def stamp_result(result: dict[str, Any], sources: Sequence[Source]) -> None:
    rest = [(key, value) for key, value in result.items() if key != CITE_KEY]
    result.clear()
    result[CITE_KEY] = [cite_entry(source) for source in sources]
    result.update(rest)
