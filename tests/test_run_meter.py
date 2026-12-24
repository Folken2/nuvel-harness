"""The run meter shows the model what its run has used of its limits, and never costs a
cached prefix.

The line and its placement first (runs/run_meter.py), then through a real ADK runner:
the meter reaches the model after each tool step and never the session, everything
before it is sent again unchanged at the next call, and once LiteLLM has written the
request in a provider's format the moving cache point is on the last tool result, ahead
of the meter, and the next request starts with the same messages up to that point.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import AsyncGenerator, ClassVar

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.models.lite_llm import _get_completion_inputs
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness import wire_names
from harness.context import ReminderSettings
from harness.context.cache_points import steady_cache_points, with_lookback_point
from harness.context.prefix_watch import FIRST, SAME, compare, fingerprint
from harness.plugins import PrefixWatchPlugin, ProgressReminderPlugin, RunLimits, RunMeterPlugin
from harness.runs import MeterSettings
from harness.runs.ceiling import Ceiling, RunBudget
from harness.runs.run_meter import LEAD, meter_line, with_meter

CEILING = Ceiling(steps=60, cost_usd=2.0, seconds=600)


# The line


def test_the_line_names_each_limit_with_what_was_used():
    line = meter_line(RunBudget(started_at=100.0, steps=12, cost_usd=0.4213), CEILING, 345.0, MeterSettings(from_share=0))

    assert line == (
        "Run meter (from the system, not the person): "
        "steps 12 of 60 (each model call and tool call is one); time 4m 05s of 10m 00s; "
        "cost $0.42 of $2.00. Plan your work to finish within these limits."
    )


def test_the_line_shows_only_the_limits_asked_for():
    settings = MeterSettings(show=frozenset({"steps"}), from_share=0)

    line = meter_line(RunBudget(started_at=0.0, steps=3, cost_usd=1.0), CEILING, 10.0, settings)

    assert line is not None and "steps 3 of 60" in line
    assert "cost" not in line and "time" not in line


def test_a_limit_with_no_bound_is_left_out_and_none_leaves_no_line():
    unbounded = Ceiling(steps=60, cost_usd=math.inf, seconds=math.inf)
    line = meter_line(RunBudget(started_at=0.0, steps=1), unbounded, 5.0, MeterSettings(from_share=0))
    assert line is not None and "cost" not in line and "time" not in line

    only_cost = MeterSettings(show=frozenset({"cost"}), from_share=0)
    assert meter_line(RunBudget(started_at=0.0), unbounded, 5.0, only_cost) is None


def test_the_line_waits_for_the_share_asked_for():
    settings = MeterSettings(from_share=0.5)

    assert meter_line(RunBudget(started_at=0.0, steps=29), CEILING, 60.0, settings) is None
    assert meter_line(RunBudget(started_at=0.0, steps=30), CEILING, 60.0, settings) is not None
    # Any one limit is enough: time is past half here.
    assert meter_line(RunBudget(started_at=0.0, steps=1), CEILING, 301.0, settings) is not None


def test_hours_read_as_hours():
    long = Ceiling(steps=60, cost_usd=2.0, seconds=7_200)

    line = meter_line(RunBudget(started_at=0.0), long, 3_725.0, MeterSettings(show=frozenset({"time"}), from_share=0))

    assert line is not None and "time 1h 02m of 2h 00m" in line


def test_settings_refuse_what_they_cannot_show():
    with pytest.raises(ValueError):
        MeterSettings(show=frozenset({"tokens"}), from_share=0)
    with pytest.raises(ValueError):
        MeterSettings(from_share=1.0)


# Where it goes


def _call(name: str = "search") -> types.Content:
    return types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="c", name=name, args={}))])


def _result(name: str = "search") -> types.Content:
    return types.Content(
        role="user", parts=[types.Part(function_response=types.FunctionResponse(id="c", name=name, response={"ok": True}))]
    )


def _text(role: str, text: str) -> types.Content:
    return types.Content(role=role, parts=[types.Part(text=text)])


LINE = LEAD + "steps 1 of 60."


def test_it_goes_last_after_tool_results_and_after_notes_that_follow_them():
    after_results = [_text("user", "go"), _call(), _result()]
    after_note = [*after_results, _text("user", "a reminder")]

    for contents in (after_results, after_note):
        out = with_meter(contents, LINE)
        assert out[:-1] == contents
        assert out[-1].role == "user" and out[-1].parts[0].text == LINE


def test_a_request_that_ends_in_the_persons_message_or_a_reply_gets_none():
    turn_start = [_text("user", "go")]
    next_turn = [_text("user", "go"), _call(), _result(), _text("model", "done"), _text("user", "and now?")]

    assert with_meter(turn_start, LINE) == turn_start
    assert with_meter(next_turn, LINE) == next_turn
    assert with_meter([], LINE) == []


def test_the_input_is_never_changed():
    contents = [_text("user", "go"), _call(), _result()]
    before = list(contents)

    with_meter(contents, LINE)

    assert contents == before


# Through ADK

SEARCHES: list[int] = []


def search(query: str) -> dict:
    """Searches."""
    SEARCHES.append(len(SEARCHES))
    return {"hits": len(SEARCHES)}


class Searcher(BaseLlm):
    """Makes ``Searcher.calls`` silent search calls, then says it's done."""

    model: str = "searcher"
    calls: ClassVar[int] = 0
    requests: ClassVar[list[LlmRequest]] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        Searcher.requests.append(llm_request.model_copy(deep=True))
        if len(SEARCHES) < Searcher.calls:
            part = types.Part(function_call=types.FunctionCall(id=f"c{len(SEARCHES)}", name="search", args={"query": "x"}))
        else:
            part = types.Part(text="done")
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=1),
        )


REMINDER = "Say what you've done and what's next."


def _run(calls: int, *, max_steps: int = 60, last_call_tokens: int = 0, state: dict | None = None, settings=MeterSettings(from_share=0)) -> list:
    SEARCHES.clear()
    Searcher.requests = []
    Searcher.calls = calls
    limits = RunLimits(max_seconds=600, max_cost_usd=2.0, max_steps=max_steps, last_call_tokens=last_call_tokens)
    runner = InMemoryRunner(
        app=App(
            name="probe",
            root_agent=LlmAgent(name="probe", model=Searcher(), tools=[FunctionTool(search)]),
            plugins=[
                limits,
                ProgressReminderPlugin(ReminderSettings(after_steps=3, text=REMINDER)),
                PrefixWatchPlugin(),
                RunMeterPlugin(limits, settings),
            ],
        )
    )

    async def go() -> list:
        session = await runner.session_service.create_session(app_name="probe", user_id="u", state=state or {})
        async for _ in runner.run_async(
            user_id="u", session_id=session.id, new_message=_text("user", "find it")
        ):
            pass
        stored = await runner.session_service.get_session(app_name="probe", user_id="u", session_id=session.id)
        return stored.events if stored else []

    return asyncio.run(go())


def _meter_at(contents: list[types.Content]) -> list[int]:
    return [i for i, content in enumerate(contents) if (content.parts or [types.Part()])[0].text and content.parts[0].text.startswith(LEAD)]


def _without_meter(request: LlmRequest) -> LlmRequest:
    copy = request.model_copy(deep=True)
    copy.contents = [content for i, content in enumerate(copy.contents) if i not in _meter_at(copy.contents)]
    return copy


def test_each_call_after_a_tool_step_ends_with_the_meter_and_the_session_never_holds_it():
    events = _run(calls=4)

    requests = Searcher.requests
    assert [_meter_at(request.contents) for request in requests] == [[]] + [[len(r.contents) - 1] for r in requests[1:]]
    # Call 2 follows one model call and one tool call.
    assert "steps 2 of 60" in requests[1].contents[-1].parts[0].text
    assert "steps 8 of 60" in requests[4].contents[-1].parts[0].text
    assert not any(_meter_at([event.content]) for event in events if event.content)


def test_everything_before_the_meter_is_sent_again_unchanged():
    _run(calls=6)

    requests = Searcher.requests
    # PrefixWatchPlugin runs before the meter, as the docs place it: every call starts as
    # the last one did, reminder included.
    prints = [fingerprint(_without_meter(request)) for request in requests]
    changes = [compare(before, after).change for before, after in zip([None, *prints], prints)]
    assert changes == [FIRST] + [SAME] * (len(prints) - 1)
    # And the meter is the only message of a call the next one doesn't start with.
    for before, after in zip(requests, requests[1:]):
        kept = _without_meter(before).contents
        assert after.contents[: len(kept)] == kept


def test_the_cache_point_lands_ahead_of_the_meter_in_the_providers_format():
    _run(calls=6)

    points = [
        {"location": "message", "role": "system", "control": {"type": "ephemeral"}},
        {"location": "message", "index": -1, "control": {"type": "ephemeral"}},
    ]

    async def sent(request: LlmRequest) -> list[dict]:
        messages, *_ = await _get_completion_inputs(request, "anthropic/claude")
        return [json.loads(json.dumps(message if isinstance(message, dict) else dict(message), default=str)) for message in messages]

    written = [asyncio.run(sent(request)) for request in Searcher.requests]
    for before, after in zip(written[1:], written[2:]):
        moved = with_lookback_point(before, steady_cache_points(before, points))
        # The point on the last message moved off it, onto a message by its index.
        assert not any(p.get("index") == -1 for p in moved)
        point = max(p["index"] for p in moved if isinstance(p.get("index"), int))
        # The point is on the last tool result, and the meter comes after it.
        assert before[point]["role"] == "tool"
        assert before[-1]["role"] == "user" and LEAD in json.dumps(before[-1])
        assert point < len(before) - 1
        # The next request sends the same bytes up to and including the point.
        assert after[: point + 1] == before[: point + 1]


def test_the_last_call_at_the_ceiling_gets_no_meter():
    _run(calls=10, max_steps=4, last_call_tokens=50)

    last = Searcher.requests[-1]
    assert "no more tools can be called" in last.contents[-1].parts[0].text
    assert not _meter_at(last.contents)


def test_a_background_task_gets_it_unless_the_product_says_not():
    _run(calls=2, state={wire_names.TASK_MARK: True})
    assert _meter_at(Searcher.requests[-1].contents)

    _run(calls=2, state={wire_names.TASK_MARK: True}, settings=MeterSettings(in_tasks=False, from_share=0))
    assert not any(_meter_at(request.contents) for request in Searcher.requests)


def test_by_default_a_run_far_from_its_limits_reads_no_meter():
    assert meter_line(RunBudget(started_at=0.0, steps=3), CEILING, 1.0, MeterSettings()) is None
    assert meter_line(RunBudget(started_at=0.0, steps=CEILING.steps // 2), CEILING, 1.0, MeterSettings()) is not None
