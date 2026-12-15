"""Each source's number in a conversation: the order it was first found in, from 1.

The numbers live in the session's state under ``wire_names.SOURCE_KEYS`` as the list of
source keys in that order, so they hold across turns, restarts and a resumed session.
Two drafts are the same source when their keys match: a file by its reference and page;
a web page by its address (scheme and host in lower case, no default port, query
parameters in order, no fragment, no trailing slash) and page; anything else by its kind
and title.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, Sequence
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .. import wire_names
from .record import Source, SourceDraft

_DEFAULT_PORTS = {"http": 80, "https": 443}


class StateLike(Protocol):
    """What is read and written of the session's state: ADK's ``State`` or a dict."""

    def get(self, key: str, default: Any = None) -> Any: ...

    def __setitem__(self, key: str, value: Any) -> None: ...


def _address(url: str) -> str:
    parts = urlsplit(url)
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port: Optional[int] = parts.port
    netloc = host if port in (None, _DEFAULT_PORTS.get(scheme)) else f"{host}:{port}"
    query = urlencode(sorted(parse_qsl(parts.query, keep_blank_values=True)))
    return urlunsplit((scheme, netloc, parts.path.rstrip("/"), query, ""))


def source_key(draft: SourceDraft) -> str:
    page = f"#{draft.page}" if draft.page is not None else ""
    if draft.file_ref is not None:
        return f"file:{draft.file_ref}{page}"
    if draft.url is not None:
        return f"url:{_address(draft.url)}{page}"
    return f"title:{draft.kind}:{draft.title}"


def saved_keys(state: StateLike) -> list[str]:
    keys = state.get(wire_names.SOURCE_KEYS)
    if not isinstance(keys, list):
        return []
    return [key for key in keys if isinstance(key, str)]


def number(state: StateLike, drafts: Sequence[SourceDraft]) -> list[Source]:
    """The drafts with their numbers, new keys added to the state. A draft repeated in one
    result is numbered once."""
    keys = saved_keys(state)
    known = len(keys)
    positions = {key: index + 1 for index, key in enumerate(keys)}
    numbered: list[Source] = []
    for draft in drafts:
        key = source_key(draft)
        if key in positions and any(source.id == positions[key] for source in numbered):
            continue
        if key not in positions:
            keys.append(key)
            positions[key] = len(keys)
        numbered.append(Source.of(positions[key], draft))
    if len(keys) != known:
        state[wire_names.SOURCE_KEYS] = keys
    return numbered
