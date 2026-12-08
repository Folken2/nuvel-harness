"""What a plugin keeps of a model call, from its request until its reply.

A response callback isn't given the request, so a plugin that needs part of it there (the
tools the reply's calls are read against, which of them took a field) carries it across.
Session state would do, but what a before-model callback writes to state is on every event
of that call: ADK copies it into each chunk of a streamed reply, and a client is sent it
again with every few words. So it is kept here, in this process's memory, and the events
stay the size of what the model said.

Kept per run and agent: an agent of a run has one model call going on at a time, and two
agents side by side in one run each have their own. Each plugin holds its own memory.
A run's entries go when it ends (``forget``); one that never says so (a run that was
stopped, whose after-run callbacks ADK doesn't call) is dropped once enough newer runs
have come. So what is kept should be small, or hold what is large weakly: up to
``RUNS_KEPT`` such entries stay.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Generic, Optional, TypeVar

from google.adk.agents.readonly_context import ReadonlyContext

T = TypeVar("T")

# Runs remembered at once. A model call takes seconds, so this is far more than are ever
# between a request and its reply; past it the oldest goes, and its reply finds nothing.
RUNS_KEPT = 1024


class CallMemory(Generic[T]):
    def __init__(self, runs_kept: int = RUNS_KEPT) -> None:
        self._runs_kept = runs_kept
        self._runs: OrderedDict[str, dict[str, T]] = OrderedDict()

    def keep(self, context: ReadonlyContext, value: T) -> None:
        """For the model call this agent is about to make, in place of its last one's."""
        run = context.invocation_id
        self._runs.setdefault(run, {})[context.agent_name] = value
        self._runs.move_to_end(run)
        while len(self._runs) > self._runs_kept:
            self._runs.popitem(last=False)

    def of(self, context: ReadonlyContext) -> Optional[T]:
        """What was kept for this agent's model call; None when nothing was."""
        return self._runs.get(context.invocation_id, {}).get(context.agent_name)

    def forget(self, invocation_id: str) -> None:
        self._runs.pop(invocation_id, None)
