"""Puts the numbers a tool result's sources got at the start of the result, in place, so
the model reads which number to cite and a cut of a long result keeps them; and at the end
of the person's message, the numbers of the files it brings."""

from __future__ import annotations

import json
from typing import Any, Sequence

from google.genai import types

from .record import Source

CITE_KEY = "cite_sources"


def cite_entry(source: Source) -> dict[str, Any]:
    entry: dict[str, Any] = {"n": source.id, "title": source.title}
    if source.page is not None:
        entry["page"] = source.page
    return entry


def stamp_result(result: dict[str, Any], sources: Sequence[Source]) -> bool:
    """Whether the numbers went in: a result that already has the key keeps its own value."""
    if CITE_KEY in result:
        return False
    rest = list(result.items())
    result.clear()
    result[CITE_KEY] = [cite_entry(source) for source in sources]
    result.update(rest)
    return True


def stamp_message(message: types.Content, sources: Sequence[Source]) -> None:
    """One more text part at the end of the message, in place: ``cite_sources: [...]``."""
    entries = json.dumps([cite_entry(source) for source in sources], ensure_ascii=False)
    message.parts = [*(message.parts or []), types.Part(text=f"{CITE_KEY}: {entries}")]
