"""Compaction when the person asks for it, between two runs.

ADK compacts by itself after a run, once the history is long enough. This does the same
work on request, whatever the size of the prompt: everything up to the agent's last reply
becomes a summary, by the app's own summarizer, and that reply stays as it was. The latest
turn's tool results go too, since they are often most of what fills a prompt; what the person
said is carried in the summary word for word (context/summary_prompt.py). The next run reads
the summary, as after any compaction. Nothing is erased: the events stay in the session.

The session is held meanwhile (``RunRegistry.held``), so no run starts on a history that is
about to change, and a session with a run going on is refused.

The answer says what the summary took the place of, in the sizes of
``context/prompt_parts.py``, so a product can say how much smaller the conversation is
before the next model call reports it. Sizes only, no text.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Optional

from google.adk.agents import InvocationContext, LlmAgent
from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.events import Event, get_active_events
from google.adk.flows.llm_flows.compaction import CompactionRequestProcessor
from google.adk.models import LlmRequest
from google.adk.sessions import BaseSessionService, Session
from google.genai import types

from ..context.prompt_parts import PromptParts, measure, summary_texts
from ..ledger import meter
from ..ledger.context import RunLedger, RunStart, current_run_ledger, set_run_ledger
from .regenerate import is_user_message
from .registry import RunKey, RunRegistry

# Below this many characters (about a thousand tokens) a summary, with its headings and
# what it carries word for word, wouldn't be shorter than what it replaces.
MIN_CHARS = 4_000


class CompactOutcome(str, enum.Enum):
    COMPACTED = "compacted"
    # Too little before the last reply to be worth a summary.
    NOTHING_TO_COMPACT = "nothing_to_compact"
    # The summarizer gave none. The history is as it was.
    FAILED = "failed"


@dataclass(frozen=True)
class CompactResult:
    outcome: CompactOutcome
    # What the summary took the place of, an earlier summary included.
    removed: PromptParts = PromptParts()
    # The new summary's size, in characters.
    summary: int = 0


def _parts_of(events: list[Event], summaries: frozenset[str]) -> PromptParts:
    contents = [event.content for event in events if event.content]
    return measure(LlmRequest(contents=contents), summaries)


def _chars(parts: PromptParts) -> int:
    return parts.summary + parts.messages + parts.tool_use


def _content_chars(content: Optional[types.Content]) -> int:
    return sum(len(part.text or "") for part in (content.parts if content else None) or [])


class _Judged(BaseEventsSummarizer):
    """The app's summarizer, asked only for a summary worth having, and what came of it."""

    def __init__(self, summarizer: BaseEventsSummarizer, summaries: frozenset[str]) -> None:
        self._summarizer = summarizer
        self._summaries = summaries
        self.result = CompactResult(CompactOutcome.NOTHING_TO_COMPACT)

    async def maybe_summarize_events(self, *, events: list[Event]) -> Optional[Event]:
        removed = _parts_of(events, self._summaries)
        if _chars(removed) < MIN_CHARS:
            return None
        # What holds if the summarizer raises: ADK logs that and goes on.
        self.result = CompactResult(CompactOutcome.FAILED)
        event = await self._summarizer.maybe_summarize_events(events=events)
        compaction = event.actions.compaction if event else None
        summary = _content_chars(compaction.compacted_content if compaction else None)
        if not summary:
            return None
        if summary >= _chars(removed):
            self.result = CompactResult(CompactOutcome.NOTHING_TO_COMPACT)
            return None
        self.result = CompactResult(CompactOutcome.COMPACTED, removed, summary)
        return event


def _last_reply_size(session: Session) -> int:
    """How many events come after the last tool result or message of the person's: the reply, or
    a call still waiting for an answer. At least one, and ADK keeps a call with its result, so
    a turn that ended on a question keeps the question."""
    size = 0
    for event in reversed(get_active_events(session.events)):
        if event.actions and event.actions.compaction:
            continue
        if event.get_function_responses() or is_user_message(event):
            break
        size += 1
    return max(size, 1)


async def compact_now(
    registry: RunRegistry,
    sessions: BaseSessionService,
    key: RunKey,
    config: EventsCompactionConfig,
    start: Optional[RunStart] = None,
) -> CompactResult:
    """Summarises the session up to its last reply. Raises ``RunActive`` while a run is going on.

    ``config`` is the app's compaction config: its summarizer writes the summary. Its triggers and
    ``event_retention_size`` are for compaction by itself and aren't read. ``start`` is whose ledger entry the call goes under;
    without it the call isn't recorded.
    """
    if config.summarizer is None:
        raise ValueError("compact_now needs a config with a summarizer (events_compaction builds one)")
    app_name, user_id, session_id = key
    with registry.held(key):
        session = await sessions.get_session(app_name=app_name, user_id=user_id, session_id=session_id)
        if session is None:
            return CompactResult(CompactOutcome.NOTHING_TO_COMPACT)
        judged = _Judged(config.summarizer, summary_texts(session.events))
        kept = _last_reply_size(session)
        before = current_run_ledger()
        set_run_ledger(_run_ledger(start))
        try:
            await _adks_pass(session, sessions, EventsCompactionConfig(summarizer=judged, token_threshold=1, event_retention_size=kept))
        finally:
            await meter.drain()
            set_run_ledger(before)
        return judged.result


async def _adks_pass(session: Session, sessions: BaseSessionService, config: EventsCompactionConfig) -> None:
    """The step ADK takes before a model call: it picks what to summarise (never a call without
    its result, never a rewound turn), carries the last summary on and appends the new one."""
    context = InvocationContext(
        session_service=sessions,
        invocation_id=Event.new_id(),
        # The step wants an agent, for its name. No agent runs here.
        agent=LlmAgent(name="compaction"),
        session=session,
        events_compaction_config=config,
    )
    async for _ in CompactionRequestProcessor().run_async(context, LlmRequest()):
        pass


def _run_ledger(start: Optional[RunStart]) -> Optional[RunLedger]:
    if start is None:
        return None
    return RunLedger(
        context=start.context,
        rates=start.rates,
        requested_model=start.requested_model,
        list_rates=start.list_rates,
    )


def as_answer(result: CompactResult) -> dict[str, Any]:
    """The result as the route answers it."""
    answer: dict[str, Any] = {"outcome": result.outcome.value}
    if result.outcome is CompactOutcome.COMPACTED:
        answer |= {"removed": result.removed.as_details(), "summary": result.summary}
    return answer
