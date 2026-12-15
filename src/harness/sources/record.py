"""A source: what an answer can cite. A tool's extractor makes a draft; the plugin gives it
its number. Both are checked where they are made, and the wire form is read back with
``parse_source``, which turns anything malformed into None."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any, Optional
from urllib.parse import urlsplit

SNIPPET_CHARS = 1000
TITLE_CHARS = 300


def _text(value: Optional[str], limit: int) -> Optional[str]:
    if value is None:
        return None
    collapsed = " ".join(value.split())
    return collapsed[:limit] or None


def _web_url(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    parts = urlsplit(value.strip())
    if parts.scheme.lower() not in ("http", "https") or not parts.netloc:
        raise ValueError(f"a source's url is http or https, not {parts.scheme!r}")
    try:
        parts.port
    except ValueError as error:
        raise ValueError("a source's url has a port from 0 to 65535") from error
    return value.strip()


@dataclass(frozen=True)
class SourceDraft:
    """What a tool found, before it has a number. ``kind`` is the product's own word for
    where it came from (web, a knowledge base, a connected drive, an upload); ``file_ref``
    names a file the product can open, and ``page`` its page, from 1."""

    kind: str
    title: str
    url: Optional[str] = None
    file_ref: Optional[str] = None
    page: Optional[int] = None
    snippet: Optional[str] = None
    thumbnail_url: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.kind.strip():
            raise ValueError("a source has a kind")
        url = _web_url(self.url)
        thumbnail = _web_url(self.thumbnail_url)
        if self.page is not None and (isinstance(self.page, bool) or not isinstance(self.page, int) or self.page < 1):
            raise ValueError("a source's page counts from 1")
        title = _text(self.title or url or self.file_ref, TITLE_CHARS) or _text(url or self.file_ref, TITLE_CHARS)
        if not title:
            raise ValueError("a source has a title, a url or a file")
        object.__setattr__(self, "kind", self.kind.strip())
        object.__setattr__(self, "title", title)
        object.__setattr__(self, "url", url)
        object.__setattr__(self, "thumbnail_url", thumbnail)
        object.__setattr__(self, "snippet", _text(self.snippet, SNIPPET_CHARS))


@dataclass(frozen=True)
class Source(SourceDraft):
    """A draft with its number in the conversation, from 1."""

    id: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if isinstance(self.id, bool) or not isinstance(self.id, int) or self.id < 1:
            raise ValueError("a source's id counts from 1")

    @classmethod
    def of(cls, number: int, draft: SourceDraft) -> Source:
        return cls(id=number, **{field.name: getattr(draft, field.name) for field in fields(SourceDraft)})

    def as_wire(self) -> dict[str, Any]:
        """The record as a client reads it: id first, empty fields left out."""
        record = asdict(self)
        return {"id": self.id, **{key: value for key, value in record.items() if key != "id" and value is not None}}


_WIRE_TYPES: dict[str, type] = {
    "id": int,
    "kind": str,
    "title": str,
    "url": str,
    "file_ref": str,
    "page": int,
    "snippet": str,
    "thumbnail_url": str,
}


def parse_source(value: object) -> Optional[Source]:
    """A wire record back as a ``Source``, or None when it isn't one."""
    if not isinstance(value, dict):
        return None
    known = {key: value[key] for key in _WIRE_TYPES if key in value}
    for key, expected in _WIRE_TYPES.items():
        item = known.get(key)
        if item is not None and (not isinstance(item, expected) or isinstance(item, bool)):
            return None
    try:
        return Source(**known)
    except (TypeError, ValueError):
        return None
