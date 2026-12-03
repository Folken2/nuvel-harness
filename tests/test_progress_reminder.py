"""After several tool steps with no words for the person, the model is reminded to say
what it's doing: once per silent stretch, in the request only.

The placement first (context/progress_reminder.py), then through a real ADK runner: the
reminder reaches the model, never the session, and the prompt's prefix stays the same
from one call to the next.
"""

from __future__ import annotations

import asyncio
from typing import AsyncGenerator, ClassVar

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness import wire_names
from harness.context import ReminderSettings, with_reminders
from harness.context.prefix_watch import FIRST, SAME, compare, fingerprint
from harness.plugins import ProgressReminderPlugin

TEXT = "Say what you've done and what's next."


def _call(name: str = "search", *, text: str = "", thought: str = "") -> types.Content:
    parts = []
    if thought:
        parts.append(types.Part(text=thought, thought=True))
    if text:
        parts.append(types.Part(text=text))
    parts.append(types.Part(function_call=types.FunctionCall(name=name, args={})))
    return types.Content(role="model", parts=parts)


def _result(name: str = "search") -> types.Content:
    return types.Content(
        role="user", parts=[types.Part(function_response=types.FunctionResponse(name=name, response={"ok": True}))]
    )


def _person(text: str = "go on") -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _said(text: str) -> types.Content:
    return types.Content(role="model", parts=[types.Part(text=text)])


def _steps(count: int, **kwargs) -> list[types.Content]:
    contents: list[types.Content] = []
    for _ in range(count):
        contents += [_call(**kwargs), _result()]
    return contents


def _reminders(contents: list[types.Content]) -> list[int]:
    return [i for i, content in enumerate(contents) if content.parts and content.parts[0].text == TEXT]


SETTINGS = ReminderSettings(after_steps=3, text=TEXT)


def test_no_reminder_before_the_count():
    contents = [_person(), *_steps(2)]

    assert _reminders(with_reminders(contents, SETTINGS)) == []


def test_one_reminder_right_after_the_results_of_the_nth_silent_step():
    contents = [_person(), *_steps(3)]

    out = with_reminders(contents, SETTINGS)

    assert _reminders(out) == [7]
    assert out[7].role == "user"
    # Everything before it is untouched, in order: the prefix a provider cached.
    assert out[:7] == contents


def test_once_per_silent_stretch_and_it_stays_where_it_first_went():
    contents = [_person(), *_steps(8)]

    out = with_reminders(contents, SETTINGS)

    assert _reminders(out) == [7]
    assert out[:7] == contents[:7] and out[8:] == contents[7:]


def test_words_for_the_person_start_the_count_again():
    # Two silent steps, then a step that says something, then three silent ones.
    contents = [_person(), *_steps(2), _call(text="Found two, checking the third."), _result(), *_steps(3)]

    assert _reminders(with_reminders(contents, SETTINGS)) == [13]


def test_a_reply_without_calls_or_a_message_from_the_person_starts_it_again():
    contents = [_person(), *_steps(2), _said("Here's what I have."), _person("more"), *_steps(2)]

    assert _reminders(with_reminders(contents, SETTINGS)) == []


def test_thinking_is_not_words_for_the_person():
    contents = [_person(), *_steps(3, thought="Next I'll look at the logs.")]

    assert _reminders(with_reminders(contents, SETTINGS)) == [7]


def test_a_tool_that_speaks_to_the_person_counts_as_words():
    settings = ReminderSettings(after_steps=3, text=TEXT, speaking_tools=frozenset({"ask_person"}))
    contents = [_person(), *_steps(2), _call("ask_person"), _result("ask_person"), *_steps(2)]

    assert _reminders(with_reminders(contents, settings)) == []


def test_results_split_over_several_messages_keep_the_reminder_after_the_last():
    contents = [_person(), *_steps(2), _call(), _result(), _result()]

    out = with_reminders(contents, SETTINGS)

    assert _reminders(out) == [8]


def test_a_step_whose_results_are_not_back_gets_no_reminder_yet():
    contents = [_person(), *_steps(2), _call()]

    assert _reminders(with_reminders(contents, SETTINGS)) == []


def test_each_silent_stretch_gets_its_own():
    contents = [_person(), *_steps(3), _said("Done with part one."), _person(), *_steps(3)]

    assert _reminders(with_reminders(contents, SETTINGS)) == [7, 16]


def test_the_input_is_never_changed():
    contents = [_person(), *_steps(3)]
    before = list(contents)

    with_reminders(contents, SETTINGS)

    assert contents == before


def test_the_count_must_be_at_least_one():
    try:
        ReminderSettings(after_steps=0)
    except ValueError:
        return
    raise AssertionError("after_steps=0 was accepted")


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
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def _run(calls: int, state: dict | None = None) -> list:
    SEARCHES.clear()
    Searcher.requests = []
    Searcher.calls = calls
    runner = InMemoryRunner(
        app=App(
            name="probe",
            root_agent=LlmAgent(name="probe", model=Searcher(), tools=[FunctionTool(search)]),
            plugins=[ProgressReminderPlugin(ReminderSettings(after_steps=3, text=TEXT))],
        )
    )

    async def go() -> list:
        session = await runner.session_service.create_session(app_name="probe", user_id="u", state=state or {})
        async for _ in runner.run_async(
            user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[types.Part(text="find it")])
        ):
            pass
        stored = await runner.session_service.get_session(app_name="probe", user_id="u", session_id=session.id)
        return stored.events if stored else []

    return asyncio.run(go())


def _texts(contents) -> list[str]:
    return [part.text for content in contents for part in (content.parts or []) if part.text]


def test_the_model_is_reminded_once_and_the_session_never_holds_it():
    events = _run(calls=6)

    with_reminder = [i for i, request in enumerate(Searcher.requests) if TEXT in _texts(request.contents)]
    # Calls 0 to 3 see 0 to 3 steps; from the 4th call on (3 steps back) the reminder is there.
    assert with_reminder == [3, 4, 5, 6]
    assert all(_texts(request.contents).count(TEXT) <= 1 for request in Searcher.requests)
    assert all(TEXT not in _texts([event.content]) for event in events if event.content)


def test_the_reminder_keeps_the_prompt_prefix_from_call_to_call():
    _run(calls=6)

    prints = [fingerprint(request) for request in Searcher.requests]
    changes = [compare(before, after).change for before, after in zip([None, *prints], prints)]

    assert changes == [FIRST] + [SAME] * (len(prints) - 1)


def test_a_background_task_gets_none_unless_the_product_says_so():
    _run(calls=6, state={wire_names.TASK_MARK: True})

    assert not any(TEXT in _texts(request.contents) for request in Searcher.requests)
