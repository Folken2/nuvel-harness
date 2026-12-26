"""Compaction on request: what is summarised, what stays, and what the caller is told."""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator, Optional

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from harness.context import CompactionSettings, events_compaction
from harness.ledger import LedgerContext, RunStart, current_run_ledger
from harness.runs.compact_now import MIN_CHARS, CompactOutcome, compact_now
from harness.runs.registry import RunActive, RunRegistry, RunStatus
from harness.service import Service, add_compact_route

KEY = ("app", "ada", "s1")
LONG = "a long passage about the harbour. " * 200


class Summarizer(BaseLlm):
    """Writes ``text``, and remembers what it was shown and in whose ledger entry."""

    text: Optional[str] = "## Work done\nThey spoke of the harbour."
    fails: bool = False
    seen: list[str] = []
    entries: list[Optional[str]] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.seen.append(llm_request.contents[0].parts[0].text)
        run = current_run_ledger()
        self.entries.append(run.context.interaction_id if run else None)
        if self.fails:
            raise RuntimeError("the provider is down")
        content = types.Content(role="model", parts=[types.Part(text=self.text)]) if self.text else None
        yield LlmResponse(content=content)


class Reads(BaseLlm):
    """The chat's model: remembers the texts of its last request."""

    texts: list[str] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.texts[:] = [part.text for c in llm_request.contents for part in c.parts or [] if part.text]
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="ok")]))


def summarizer(**fields) -> Summarizer:
    return Summarizer(model="summary", seen=[], entries=[], **fields)


def config(model: Summarizer):
    return events_compaction(CompactionSettings(interval=50, overlap=1, token_threshold=10**9, retention=20), lambda: model)


def said(author: str, turn: str, *parts: types.Part) -> Event:
    return Event(author=author, invocation_id=turn, content=types.Content(role="user" if author == "user" else "model", parts=list(parts)))


def turn(name: str, *texts: str) -> list[Event]:
    """A turn: the person's message, then the agent's."""
    return [said("user" if n == 0 else "agent", name, types.Part(text=text)) for n, text in enumerate(texts)]


def tool_step(name: str, call_id: str, result: str) -> list[Event]:
    call = types.FunctionCall(id=call_id, name="look", args={"q": "x"})
    response = types.FunctionResponse(id=call_id, name="look", response={"result": result})
    return [said("agent", name, types.Part(function_call=call)), said("agent", name, types.Part(function_response=response))]


async def stored(events: list[Event]) -> InMemorySessionService:
    sessions = InMemorySessionService()
    session = await sessions.create_session(app_name=KEY[0], user_id=KEY[1], session_id=KEY[2])
    for n, event in enumerate(events):
        event.timestamp = 1_000.0 + n
        await sessions.append_event(session, event)
    return sessions


async def summaries(sessions: InMemorySessionService) -> list[Event]:
    session = await sessions.get_session(app_name=KEY[0], user_id=KEY[1], session_id=KEY[2])
    return [event for event in session.events if event.actions.compaction]


def compact(events: list[Event], model: Summarizer):
    async def scenario():
        sessions = await stored(events)
        result = await compact_now(RunRegistry(), sessions, KEY, config(model))
        return result, sessions

    return asyncio.run(scenario())


def test_the_next_call_reads_the_summary_and_the_last_reply_word_for_word():
    model, chat = summarizer(), Reads(model="chat", texts=[])

    async def scenario():
        sessions = await stored([*turn("t1", "tell me of the harbour", LONG), *turn("t2", "and the tide?", "It turns at six.")])
        result = await compact_now(RunRegistry(), sessions, KEY, config(model))
        app = App(name="app", root_agent=LlmAgent(name="agent", model=chat))
        async for _ in Runner(app=app, session_service=sessions).run_async(
            user_id=KEY[1], session_id=KEY[2], new_message=types.Content(role="user", parts=[types.Part(text="thanks")])
        ):
            pass
        return result

    result = asyncio.run(scenario())

    assert result.outcome is CompactOutcome.COMPACTED
    assert "It turns at six." not in model.seen[0]
    assert LONG not in chat.texts
    assert any("They spoke of the harbour." in text for text in chat.texts)
    # The person's own words, carried after the summary; then the reply, then the new message.
    assert any("and the tide?" in text for text in chat.texts[:-2])
    assert chat.texts[-2:] == ["It turns at six.", "thanks"]


def test_it_says_what_the_summary_took_the_place_of_by_part():
    result, sessions = compact(
        [*turn("t1", "look it up"), *tool_step("t1", "c1", LONG), said("agent", "t1", types.Part(text="found it")), *turn("t2", "thanks", "welcome")],
        summarizer(),
    )

    assert result.removed.messages == len("look it up") + len("found it") + len("thanks")
    assert result.removed.tool_use >= len(LONG)
    [event] = asyncio.run(summaries(sessions))
    assert result.summary == sum(len(part.text) for part in event.actions.compaction.compacted_content.parts)


def test_a_second_time_takes_in_the_first_summary_and_counts_it_as_one():
    async def scenario():
        sessions = await stored([*turn("t1", "tell me", LONG), *turn("t2", "more", LONG)])
        first = await compact_now(RunRegistry(), sessions, KEY, config(summarizer()))
        session = await sessions.get_session(app_name=KEY[0], user_id=KEY[1], session_id=KEY[2])
        for event in turn("t3", "and last?", "That is all."):
            await sessions.append_event(session, event)
        model = summarizer(text="Both parts.")
        return first, await compact_now(RunRegistry(), sessions, KEY, config(model)), model

    first, second, model = asyncio.run(scenario())

    assert "They spoke of the harbour." in model.seen[0]
    assert second.removed.summary == first.summary


def test_the_latest_turns_tool_results_go_too_and_its_reply_stays():
    # One turn that read a lot, as most long prompts are.
    result, sessions = compact([*turn("t1", "look it up"), *tool_step("t1", "c1", LONG), *tool_step("t1", "c2", LONG), said("agent", "t1", types.Part(text="found it"))], summarizer())
    assert result.outcome is CompactOutcome.COMPACTED
    assert result.removed.tool_use >= 2 * len(LONG)
    [event] = asyncio.run(summaries(sessions))
    assert event.actions.compaction.end_timestamp == 1_004.0


def test_a_turn_that_ended_on_a_question_keeps_the_question():
    _, sessions = compact([*turn("t1", "look it up"), *tool_step("t1", "c1", LONG), *tool_step("t1", "ask", "waiting")], summarizer())
    [event] = asyncio.run(summaries(sessions))
    assert event.actions.compaction.end_timestamp == 1_002.0


def test_only_a_reply_after_a_short_message_is_nothing_to_compact_and_no_call_is_made():
    model = summarizer()
    result, sessions = compact(turn("t1", "tell me", LONG), model)
    assert result.outcome is CompactOutcome.NOTHING_TO_COMPACT
    assert model.seen == [] and asyncio.run(summaries(sessions)) == []


def test_too_little_to_be_worth_a_summary_makes_no_call():
    model = summarizer()
    result, _ = compact([*turn("t1", "hi", "x" * (MIN_CHARS - 10)), *turn("t2", "bye", "bye")], model)
    assert result.outcome is CompactOutcome.NOTHING_TO_COMPACT and model.seen == []


@pytest.mark.parametrize("model", [summarizer(fails=True), summarizer(text=None)], ids=["raises", "says nothing"])
def test_a_summarizer_that_gives_nothing_is_a_failure_and_changes_nothing(model):
    result, sessions = compact([*turn("t1", "tell me", LONG), *turn("t2", "ok", "ok")], model)
    assert result.outcome is CompactOutcome.FAILED
    assert asyncio.run(summaries(sessions)) == []


def test_a_summary_longer_than_what_it_replaces_is_dropped():
    result, sessions = compact([*turn("t1", "tell me", LONG), *turn("t2", "ok", "ok")], summarizer(text=LONG * 2))
    assert result.outcome is CompactOutcome.NOTHING_TO_COMPACT
    assert asyncio.run(summaries(sessions)) == []


def test_no_run_starts_while_it_works_and_the_last_run_is_still_the_one_answered():
    async def scenario():
        registry = RunRegistry()
        last = registry.reserve(KEY)
        with pytest.raises(RunActive):
            with registry.held(KEY):
                pass
        last.end(RunStatus.FINISHED)
        with registry.held(KEY):
            for taken in (registry.reserve, lambda key: registry.restore(key, 0.0)):
                with pytest.raises(RunActive):
                    taken(KEY)
            assert registry.get(KEY) is last
            registry.reserve(("app", "ada", "another"))
        registry.reserve(KEY)

    asyncio.run(scenario())


def read_start(state) -> Optional[RunStart]:
    entry = state.get("entry")
    return RunStart(context=LedgerContext(interaction_id=entry, run_id="r1")) if entry else None


def test_the_route_answers_each_outcome_and_the_call_goes_under_the_entry_it_names():
    model, registry, app = summarizer(), RunRegistry(), FastAPI()
    sessions = asyncio.run(stored([*turn("t1", "tell me", LONG), *turn("t2", "ok", "ok")]))
    add_compact_route(Service(app, registry, sessions=sessions), config(model), read_start)
    client, path = TestClient(app), "/runs/apps/app/users/ada/sessions/s1/compact"

    assert client.post(path, content=b"[]").status_code == 400
    run = registry.reserve(KEY)
    busy = client.post(path, json={"state": {}})
    assert (busy.status_code, busy.json()) == (409, {"error": "run_active"})
    run.end(RunStatus.FINISHED)

    done = client.post(path, json={"state": {"entry": "i1"}})
    assert done.status_code == 200 and done.json()["outcome"] == "compacted"
    assert done.json()["removed"]["messages"] > len(LONG) and done.json()["summary"] > 0
    assert model.entries == ["i1"]

    again = client.post(path, json={"state": {}})
    assert again.json() == {"outcome": "nothing_to_compact"}
    unknown = client.post(path.replace("s1", "nobody"), json={"state": {}})
    assert unknown.json() == {"outcome": "nothing_to_compact"}
