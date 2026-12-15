"""Each source's number in a conversation: the order it was first found in, from 1.

The numbers live in the session's state under ``wire_names.SOURCE_KEYS`` as the list of
source keys in that order, so they hold across turns, restarts and a resumed session.
Two drafts are the same source when their keys match: a web page by its address (scheme
and host in lower case, no fragment, no trailing slash), a file by its reference and
page, anything else by its kind and title.
"""

from __future__ import annotations

from typing import Any, MutableMapping, Sequence
from urllib.parse import urlsplit, urlunsplit

from .. import wire_names
from .record import Source, SourceDraft


def source_key(draft: SourceDraft) -> str:
    if draft.file_ref is not None:
        return f"file:{draft.file_ref}#{draft.page or ''}"
    if draft.url is not None:
        parts = urlsplit(draft.url)
        path = parts.path.rstrip("/")
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))
    return f"{draft.kind}:{draft.title}"


def saved_keys(state: MutableMapping[str, Any]) -> list[str]:
    keys = state.get(wire_names.SOURCE_KEYS)
    if not isinstance(keys, list):
        return []
    return [key for key in keys if isinstance(key, str)]


def number(state: MutableMapping[str, Any], drafts: Sequence[SourceDraft]) -> list[Source]:
    """The drafts with their numbers, new keys added to the state. A draft repeated in one
    result is numbered once."""
    keys = saved_keys(state)
    positions = {key: index + 1 for index, key in enumerate(keys)}
    numbered: list[Source] = []
    seen: set[int] = set()
    for draft in drafts:
        key = source_key(draft)
        if key not in positions:
            keys.append(key)
            positions[key] = len(keys)
        if positions[key] not in seen:
            seen.add(positions[key])
            numbered.append(Source.of(positions[key], draft))
    if len(keys) != len(saved_keys(state)):
        state[wire_names.SOURCE_KEYS] = keys
    return numbered
