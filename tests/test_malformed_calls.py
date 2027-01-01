"""A tool call whose arguments aren't JSON: the model is asked for it again, twice running at
most, through a whole ADK run, ADK's own LiteLLM model, and a local provider that writes it."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from typing import Any

import pytest
import test_ask_again
from google.adk.agents import LlmAgent, RunConfig
from google.adk.agents.run_config import StreamingMode
from google.adk.apps import App
from google.adk.models import LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types
from test_ask_again import WHOLE, _chunk, _model, _Prices, _said, _Store

from harness import wire_names
from harness.ledger import MODEL, REGISTRY, Kind
from harness.ledger.context import LedgerContext, RunStart
from harness.ledger.writer import LedgerWriter, install
from harness.plugins import BadRepliesPlugin, LedgerPlugin, RunLimits
from harness.replies import malformed_call

# Its fixtures: the local provider, and the ledger cleared after each test.
provider, clean = test_ask_again.provider, test_ask_again.clean

SAVED: list[str] = []


def save(title: str) -> dict:
    """Saves a title."""
    SAVED.append(title)
    return {"ok": True}


def _call(arguments: str, index: int = 0) -> dict[str, Any]:
    call = {"index": index, "id": f"c{index}", "type": "function", "function": {"name": "save", "arguments": arguments}}
    return _chunk({"tool_calls": [call]})


USAGE = {
    "id": "g", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [],
    "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
}
CALLED = [_chunk({}, "tool_calls"), USAGE, "[DONE]"]
BROKEN = '{"title": "the "late" ones"}'
MALFORMED = [*_said("Saving"), _call(BROKEN), *CALLED]
GOOD = [_call('{"title": "late"}'), *CALLED]
ANSWER = [*_said("Saved."), *WHOLE]


def _run(server: Any, *plugins: Any, store: _Store | None = None) -> list[Any]:
    """The events a client gets."""
    SAVED.clear()
    agent = LlmAgent(name="probe", model=_model(server), tools=[FunctionTool(save)])
    runner = InMemoryRunner(app=App(name="probe", root_agent=agent, plugins=[*plugins]))

    async def go() -> list[Any]:
        if store is not None:
            install(LedgerWriter(store, _Prices()))
        session = await runner.session_service.create_session(app_name="probe", user_id="u")
        said = types.Content(role="user", parts=[types.Part(text="go")])
        return [
            event
            async for event in runner.run_async(
                user_id="u", session_id=session.id, new_message=said,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
        ]

    return asyncio.run(go())


def _errors(events: list[Any]) -> list[str]:
    return [str(event.error_code) for event in events if event.error_code]


def test_one_malformed_call_then_a_good_one_finishes_the_turn(provider):
    server = provider(MALFORMED, GOOD, ANSWER)
    events = _run(server, BadRepliesPlugin())
    assert _errors(events) == [] and SAVED == ["late"]
    assert events[-1].content.parts[0].text == "Saved."
    first, second = server.requests[0]["messages"], server.requests[1]["messages"]
    # What was sent before is sent again as it was, so a cached prefix holds, and the model
    # reads its own words, then what was wrong: no call of its own, and none of ours.
    assert second[: len(first)] == first
    assert [(m["role"], bool(m.get("tool_calls"))) for m in second[len(first):]] == [("assistant", False), ("user", False)]
    assert malformed_call.NOTE in json.dumps(second[-1], ensure_ascii=False)


def test_a_model_that_never_writes_a_good_one_ends_with_the_error(provider):
    server = provider(MALFORMED)
    events = _run(server, BadRepliesPlugin())
    assert len(server.requests) == 3
    assert len(_errors(events)) == 1 and "MALFORMED_FUNCTION_CALL" in _errors(events)[0] and SAVED == []


def test_without_the_plugin_one_malformed_call_ends_the_run(provider):
    server = provider(MALFORMED, GOOD, ANSWER)
    assert len(_errors(_run(server))) == 1 and len(server.requests) == 1


def test_only_broken_calls_in_a_row_count(provider):
    server = provider(MALFORMED, MALFORMED, GOOD, MALFORMED, MALFORMED, GOOD, ANSWER)
    events = _run(server, BadRepliesPlugin())
    assert _errors(events) == [] and SAVED == ["late", "late"]


def test_a_good_call_beside_a_broken_one_does_not_run(provider):
    server = provider([_call('{"title": "a"}'), _call(BROKEN, 1), *CALLED], GOOD, ANSWER)
    _run(server, BadRepliesPlugin())
    assert SAVED == ["late"]


def test_a_whole_reply_keeps_its_text_and_loses_its_calls():
    call = types.Part(function_call=types.FunctionCall(name="save", args={"title": "a"}))
    reply = LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text="Saving"), call]),
        finish_reason=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_code=types.FinishReason.MALFORMED_FUNCTION_CALL,
        error_message="save",
    )
    assert malformed_call.is_malformed(reply)
    malformed_call.drop_calls(reply)
    malformed_call.clear_error(reply)
    assert [part.text for part in reply.content.parts] == ["Saving"] and reply.error_code is None


def test_on_the_runs_last_call_it_is_no_error_and_nothing_is_asked_again(provider):
    server = provider(GOOD, MALFORMED, ANSWER)
    limits = RunLimits(max_seconds=60, max_cost_usd=10, max_steps=2, last_call_tokens=100)
    events = _run(server, limits, BadRepliesPlugin())
    assert _errors(events) == [] and len(server.requests) == 2
    assert wire_names.PAUSED in events[-1].custom_metadata


def test_reasoning_that_led_only_to_the_broken_call_is_not_sent_back(provider):
    thought = _chunk({"role": "assistant", "reasoning_content": "They want it saved."})
    server = provider([thought, _call(BROKEN), *CALLED], GOOD, ANSWER)
    _run(server, BadRepliesPlugin())
    assert SAVED == ["late"]
    first, second = server.requests[0]["messages"], server.requests[1]["messages"]
    assert [m["role"] for m in second[len(first):]] == ["user"]


@pytest.mark.parametrize("words", [_said("Saving"), []], ids=["after some words", "alone"])
def test_the_ledger_has_each_malformed_reply_paid_and_marked(provider, monkeypatch, words):
    monkeypatch.setattr(REGISTRY, "_kinds", {MODEL: Kind("agent.model_call", "model", "chat", "assistant_response")})
    server = provider([*words, _call(BROKEN), *CALLED], GOOD, ANSWER)
    store = _Store()
    start = RunStart(context=LedgerContext(interaction_id="i", run_id="r"), rates=None, requested_model=None)
    _run(server, BadRepliesPlugin(), LedgerPlugin(lambda state: start), store=store)
    rows = [store.settled[key] for key in store.started]
    assert [row["status"] for row in rows] == ["completed"] * 3
    assert [row["details"].get("bad_reply") for row in rows] == ["malformed_call", None, None]
    assert rows[0]["tokens_in"] == 100 and Decimal(rows[0]["cost_usd"]) > 0
