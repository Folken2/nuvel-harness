"""A service's tracing: the recorder, its writer, and the one that is on now."""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator
from typing import Optional

from opentelemetry import trace

from .options import TraceOptions
from .recorder import Recorder
from .store import TraceStore
from .writer import TraceWriter

_current: Optional[Tracing] = None


class Tracing:
    def __init__(self, options: TraceOptions, store: Optional[TraceStore]) -> None:
        """With no store, spans are only named, for a tool they are sent to."""
        self.options = options
        self.recorder = Recorder(keep=store is not None)
        self.writer = TraceWriter(self.recorder, store, text=options.text) if store is not None else None

    def attach(self) -> None:
        """Starts listening, once the process has a tracer provider (ADK's server makes it)."""
        add = getattr(trace.get_tracer_provider(), "add_span_processor", None)
        if add is None:
            raise RuntimeError("no tracer provider to listen to: build the service first")
        add(self.recorder)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        """Writes beside the service for as long as it runs."""
        if self.writer is None:
            yield
            return
        async with self.writer.running():
            yield

    async def erase(self, app_name: str, user_id: str, conversation_id: Optional[str] = None) -> None:
        """What is kept of a conversation, or of a person."""
        if self.writer is not None:
            await self.writer.erase(app_name, user_id, conversation_id)


def use_tracing(tracing: Optional[Tracing]) -> None:
    """The tracing ``TracePlugin`` uses; the whole process has one, as a service does."""
    global _current
    _current = tracing


def current_tracing() -> Optional[Tracing]:
    return _current
