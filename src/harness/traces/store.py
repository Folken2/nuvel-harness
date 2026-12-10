"""Where traces are kept: what a store takes."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from .versions import Version


@dataclass
class SpanRow:
    """One step of a run. ``span`` is keyed by column (``sql_store.py``). Its texts are
    hashes there, and ``texts`` has each by its hash."""

    span: dict[str, Any]
    texts: dict[str, str] = field(default_factory=dict)
    versions: list[Version] = field(default_factory=list)


class TraceStore(Protocol):
    async def write(self, rows: Sequence[SpanRow], texts: Mapping[str, str]) -> None:
        """Steps of one conversation and the texts they name: all of it or none. A repeat
        changes nothing. An ``IntegrityError`` says the conversation is gone; an error
        that the database is away has it tried again; any other loses the steps."""
        ...

    async def write_versions(self, versions: Sequence[Version]) -> None:
        """Each version not seen before."""
        ...

    async def erase(self, app_name: str, user_id: str, conversation_id: Optional[str]) -> None:
        """Everything of a conversation, or of a person with no conversation."""
        ...
