"""What a service's traces keep, and where."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Optional

from google.adk.agents.invocation_context import InvocationContext

from .owner import TraceOwner, owner_of_session
from .store import TraceStore
from .versions import Version, versions_of_agent


@dataclass(frozen=True)
class TraceOptions:
    # None: tables of its own in the session database. With sessions in memory there is
    # none, and traces go only to a tool they are sent to.
    store: Optional[TraceStore] = None
    # Whether a step keeps its text: messages, the prompt, what tools were asked and said.
    # The session database holds most of it already. ADK puts it on the spans, so where the
    # deployment also sends those to a tool (OTEL_EXPORTER_OTLP_*), the tool gets it too.
    text: bool = True
    # Whose run it is. None from it: that run isn't kept.
    owner: Callable[[InvocationContext], Optional[TraceOwner]] = owner_of_session
    # What the run works with. Its tools are read from its model calls.
    versions: Callable[[InvocationContext], Awaitable[list[Version]]] = versions_of_agent
