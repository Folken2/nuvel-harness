"""Collects the spans ADK makes while a run goes on, each with the run it belongs to.

ADK traces every run already (``google.adk.telemetry``): the run, the agent's turn, each
model call and each tool call, with OpenTelemetry's own attribute names. This is the
processor that takes them. It only queues them, so tracing never slows a run; the writer
(``writer.py``) does the rest.

A span says nothing about whose run it is, so ``TracePlugin`` names the run on its first
span and every span below it inherits that. Spans outside a named run are left alone.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor

from .owner import TraceOwner
from .versions import Version

# A model call's span holds its whole conversation, so few wait at once: past this many
# (the database is away) spans are lost.
MAX_WAITING = 300


@dataclass
class TracedRun:
    """The run a span belongs to."""

    owner: TraceOwner
    span_id: int = 0
    # Another run started it: a background task. Any other span above a run's isn't kept.
    nested: bool = False
    # Filled as the run goes on: its tools are known once it calls a model.
    versions: dict[str, Version] = field(default_factory=dict)
    # What a model call cost, by its event's id. Known after its span has ended.
    costs: dict[str, float] = field(default_factory=dict)
    # Its conversation was deleted while it ran: nothing more of it is kept.
    erased: bool = False

    def use(self, versions: list[Version]) -> None:
        self.versions.update({version.key: version for version in versions})

    def is_of(self, app_name: str, user_id: str, conversation_id: Optional[str]) -> bool:
        """Whether it is that person's, in that conversation when one is named."""
        mine = (self.owner.app_name, self.owner.user_id) == (app_name, user_id)
        return mine and conversation_id in (None, self.owner.conversation_id)


@dataclass(frozen=True)
class Ended:
    """A finished span, waiting to be written."""

    span: ReadableSpan
    run: TracedRun
    at: float


class Recorder(SpanProcessor):
    def __init__(self, *, keep: bool) -> None:
        """``keep`` False names spans for a tool they are sent to, and keeps none."""
        self._keep = keep
        self._live: dict[int, TracedRun] = {}
        self._waiting: deque[Ended] = deque(maxlen=MAX_WAITING)

    def begin_run(self, run: TracedRun) -> None:
        """Names the run on the span that is open now, its first."""
        span = trace.get_current_span()
        if not isinstance(span, Span) or not span.is_recording():
            return
        run.span_id = span.get_span_context().span_id
        run.nested = span.parent is not None and span.parent.span_id in self._live
        self._live[run.span_id] = run
        self._mark(span, run)
        span.set_attributes(dict(run.owner.attributes))
        span.set_attributes({f"harness.version.{v.kind}.{v.name}": v.hash for v in run.versions.values()})

    def current_run(self) -> Optional[TracedRun]:
        """The run whose span is open now."""
        return self._live.get(trace.get_current_span().get_span_context().span_id)

    @staticmethod
    def _mark(span: Span, run: TracedRun) -> None:
        # The names every tool reads a conversation and a person from.
        span.set_attribute("session.id", run.owner.conversation_id)
        span.set_attribute("user.id", run.owner.user_id)
        span.set_attribute("harness.run_id", run.owner.run_id)

    def on_start(self, span: Span, parent_context: Optional[Context] = None) -> None:
        run = self._live.get(span.parent.span_id) if span.parent else None
        if run is not None:
            self._live[span.get_span_context().span_id] = run
            self._mark(span, run)

    def on_end(self, span: ReadableSpan) -> None:
        run = self._live.pop(span.context.span_id, None) if span.context else None
        if run is not None and self._keep and not run.erased:
            self._waiting.append(Ended(span, run, time.monotonic()))

    def take(self, settled_for: float = 0) -> list[Ended]:
        """The spans that ended at least ``settled_for`` seconds ago, oldest first."""
        until = time.monotonic() - settled_for
        taken = []
        while self._waiting and self._waiting[0].at <= until:
            taken.append(self._waiting.popleft())
        return taken

    def put_back(self, spans: list[Ended]) -> None:
        self._waiting.extendleft(reversed(spans))

    def forget(self, app_name: str, user_id: str, conversation_id: Optional[str]) -> None:
        """Drops what waits of a conversation, or of a person, and of their runs going on."""
        for run in self._live.values():
            run.erased = run.erased or run.is_of(app_name, user_id, conversation_id)
        kept = [e for e in self._waiting if not e.run.is_of(app_name, user_id, conversation_id)]
        self._waiting.clear()
        self._waiting.extend(kept)
