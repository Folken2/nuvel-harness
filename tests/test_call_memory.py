"""What a plugin keeps of a model call until its reply: per run and agent, bounded, and
never on the events a streamed reply sends."""

from __future__ import annotations

import asyncio
import gc
import weakref
from types import SimpleNamespace
from typing import Any, AsyncGenerator, ClassVar

from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.apps import App
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness.call_memory import CallMemory
from harness.plugins import BadRepliesPlugin
from harness.plugins.plan_field import PlanFieldPlugin


def _call(run: str, agent: str = "main") -> Any:
    return SimpleNamespace(invocation_id=run, agent_name=agent)


def test_what_is_kept_is_found_by_the_same_run_and_agent_only():
    memory: CallMemory[str] = CallMemory()
    memory.keep(_call("run-1"), "first")
    memory.keep(_call("run-1", "helper"), "the helper's")
    memory.keep(_call("run-2"), "another run's")
    assert memory.of(_call("run-1")) == "first" and memory.of(_call("run-1", "helper")) == "the helper's"
    assert memory.of(_call("run-2")) == "another run's"
    assert memory.of(_call("run-3")) is None and memory.of(_call("run-2", "helper")) is None
    # The next model call of the same agent takes the place of its last.
    memory.keep(_call("run-1"), "second")
    assert memory.of(_call("run-1")) == "second" and memory.of(_call("run-1", "helper")) == "the helper's"


def test_a_run_is_forgotten_when_it_ends_or_once_enough_newer_ones_came():
    memory: CallMemory[int] = CallMemory(runs_kept=3)
    for number in range(3):
        memory.keep(_call(f"run-{number}"), number)
    memory.forget("run-1")
    memory.forget("never seen")
    assert [memory.of(_call(f"run-{number}")) for number in range(3)] == [0, None, 2]
    # run-0 is used again, so run-2 is now the one unused for longest.
    memory.keep(_call("run-0"), 10)
    memory.keep(_call("run-3"), 3)
    memory.keep(_call("run-4"), 4)
    assert [memory.of(_call(f"run-{number}")) for number in range(5)] == [10, None, None, 3, 4]


def test_a_call_that_never_ends_keeps_no_request_in_memory():
    """ADK doesn't call the after-run callbacks of a run that was stopped, so what a
    plugin kept of its last model call stays until enough newer runs have come. That
    must not be the request and every tool it declared."""
    plugin = BadRepliesPlugin()
    declared = types.Tool(function_declarations=[types.FunctionDeclaration(name="save", description="Saves.")])
    request = LlmRequest(contents=[], config=types.GenerateContentConfig(tools=[declared]))
    context: Any = SimpleNamespace(invocation_id="stopped", agent_name="main", state={})
    asyncio.run(plugin.before_model_callback(callback_context=context, llm_request=request))
    held = weakref.ref(declared)
    del request, declared
    gc.collect()
    assert held() is None
    # The reply of a call whose request is gone is read against no tools, and says so.
    reply = LlmResponse(content=types.Content(role="model", parts=[types.Part(text="done")]))
    assert asyncio.run(plugin.after_model_callback(callback_context=context, llm_response=reply)) is None


# --- through ADK: a streamed reply ---------------------------------------------------------


def save(count: int, title: str) -> dict:
    """Saves a count under a title.

    Args:
        count: How many.
        title: What they are.
    """
    return {"ok": True}


class Streaming(BaseLlm):
    """Says a few words in chunks, calls the tool with a number sent as text, then ends."""

    model: str = "streaming"
    calls: ClassVar[int] = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        Streaming.calls += 1
        words = ["Saving ", "it ", "now."] if Streaming.calls == 1 else ["Done."]
        for word in words:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=word)]), partial=True)
        parts = [types.Part(text="".join(words))]
        if Streaming.calls == 1:
            parts.append(types.Part(function_call=types.FunctionCall(id="c1", name="save", args={"count": "5", "title": "q3"})))
        yield LlmResponse(content=types.Content(role="model", parts=parts))


def _events(plugins: list) -> list[Event]:
    Streaming.calls = 0
    runner = InMemoryRunner(
        app=App(
            name="probe",
            root_agent=LlmAgent(name="probe", model=Streaming(), tools=[FunctionTool(save)]),
            plugins=plugins,
        )
    )

    async def go() -> list[Event]:
        session = await runner.session_service.create_session(app_name="probe", user_id="u")
        return [
            event
            async for event in runner.run_async(
                user_id="u",
                session_id=session.id,
                new_message=types.Content(role="user", parts=[types.Part(text="save it")]),
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
        ]

    return asyncio.run(go())


def _frame(event: Event) -> str:
    """An event as a client is sent it, without what differs from run to run."""
    return event.model_dump_json(exclude_none=True, by_alias=True, exclude={"id", "invocation_id", "timestamp"})


def test_a_streamed_chunk_carries_what_the_model_said_and_nothing_of_the_harness():
    plain = _events([])
    ours = _events([BadRepliesPlugin(), PlanFieldPlugin()])
    chunks = [event for event in ours if event.partial]
    assert len(chunks) == 4
    # What the plugins keep for the reply (the call's tools and their schemas, which of
    # them took a field) is in their own memory: an event's state holds none of it, so a
    # chunk is as long as plain ADK's, whatever the number of tools.
    assert all(not event.actions.state_delta for event in ours)
    assert [_frame(event) for event in chunks] == [_frame(event) for event in plain if event.partial]


def test_the_reply_is_still_read_against_its_request():
    # The number sent as text reached the tool as a number: the reply callback found the
    # tools its request declared.
    events = _events([BadRepliesPlugin(), PlanFieldPlugin()])
    calls = [part.function_call for event in events if not event.partial for part in event.content.parts or [] if part.function_call]
    assert [call.args for call in calls] == [{"count": 5, "title": "q3"}]
