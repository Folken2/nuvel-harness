"""A message's files as sources, through a real ADK run on a stored session: the model
reads their numbers at the end of the message, the client reads the records on the run's
first event, a tool's sources number on after them, and the saved session keeps them."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from harness import wire_names
from harness.plugins import SourcesPlugin
from harness.sources import CITE_KEY, SourceDraft, ToolCall

APP = "probe"
USER = "u"
SESSION = "s1"


async def search(query: str) -> dict:
    """Finds pages."""
    return {"hits": [{"title": "A page", "url": f"https://a.test/{query}"}]}


def web(call: ToolCall) -> list[SourceDraft]:
    if call.name != "search":
        return []
    return [SourceDraft(kind="web", title=hit["title"], url=hit["url"]) for hit in call.result["hits"]]


def files(message: types.Content) -> list[SourceDraft]:
    """Every named document the message brings."""
    return [
        SourceDraft(kind="upload", title=part.inline_data.display_name, file_ref=part.inline_data.display_name)
        for part in message.parts or []
        if part.inline_data and part.inline_data.display_name
    ]


def broken(message: types.Content) -> list[SourceDraft]:
    raise RuntimeError("a bad extractor")


class ScriptedLlm(BaseLlm):
    """Turn by turn: one search when ``searches`` says so, then the answer."""

    model: str = "scripted"
    searches: list = []
    answers: list = []
    seen: list = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        self.seen.append(llm_request.contents)
        last = llm_request.contents[-1]
        answered = any(part.function_response for part in last.parts or [])
        turn = sum(1 for content in llm_request.contents if content.role == "user" and not any(p.function_response for p in content.parts or []))
        query = self.searches[turn - 1]
        if query and not answered:
            call = types.FunctionCall(id=f"call-{turn}", name="search", args={"query": query})
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(function_call=call)]))
            return
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text=self.answers[turn - 1])]))


def pdf(name: str) -> types.Part:
    return types.Part(inline_data=types.Blob(mime_type="application/pdf", data=b"%PDF", display_name=name))


def scenario(llm: ScriptedLlm, messages: list[list[types.Part]], extractors=(files,)):
    agent = LlmAgent(name=APP, model=llm, tools=[search])
    sessions = InMemorySessionService()
    runner = Runner(app=App(name=APP, root_agent=agent, plugins=[SourcesPlugin([web], extractors)]), session_service=sessions)

    async def go():
        await sessions.create_session(app_name=APP, user_id=USER, session_id=SESSION)
        events: list[list[Event]] = []
        for parts in messages:
            message = types.Content(role="user", parts=parts)
            events.append([event async for event in runner.run_async(user_id=USER, session_id=SESSION, new_message=message)])
        return events, await sessions.get_session(app_name=APP, user_id=USER, session_id=SESSION)

    return asyncio.run(go())


def stamp_of(content: types.Content) -> list[dict]:
    text = (content.parts or [])[-1].text or ""
    assert text.startswith(f"{CITE_KEY}: ")
    return json.loads(text[len(CITE_KEY) + 2 :])


def metadata(events: list[Event], key: str) -> list:
    return [event.custom_metadata[key] for event in events if event.custom_metadata and key in event.custom_metadata]


def test_a_messages_files_are_numbered_before_what_its_tools_find():
    llm = ScriptedLlm(searches=["q", None], answers=["Up [1 p.4], see [3].", "Again [2 p.1][1]."], seen=[])
    first = [types.Part(text="Compare these"), pdf("plan.pdf"), pdf("budget.pdf")]
    second = [types.Part(text="And now"), pdf("budget.pdf")]
    (one, two), saved = scenario(llm, [first, second])

    # The model reads the numbers at the end of the person's message.
    asked = llm.seen[0][-1]
    assert stamp_of(asked) == [{"n": 1, "title": "plan.pdf"}, {"n": 2, "title": "budget.pdf"}]
    # The client reads the records on the run's first event, once.
    assert metadata(one, wire_names.MESSAGE_SOURCES) == [
        [
            {"id": 1, "kind": "upload", "title": "plan.pdf", "file_ref": "plan.pdf"},
            {"id": 2, "kind": "upload", "title": "budget.pdf", "file_ref": "budget.pdf"},
        ]
    ]
    assert one[0].custom_metadata and wire_names.MESSAGE_SOURCES in one[0].custom_metadata
    # The tool's page numbers on after the files.
    assert [record["id"] for sent in metadata(one, wire_names.SOURCES) for records in sent.values() for record in records] == [3]
    assert metadata(one, wire_names.CITATIONS) == [{"used": [1, 3], "invented": []}]

    # A file brought again keeps its number, and nothing new is saved for it.
    assert stamp_of(llm.seen[-1][-1]) == [{"n": 2, "title": "budget.pdf"}]
    assert metadata(two, wire_names.CITATIONS) == [{"used": [2, 1], "invented": []}]
    assert saved is not None
    assert saved.state[wire_names.SOURCE_KEYS] == ["file:plan.pdf", "file:budget.pdf", "url:https://a.test/q"]
    # The saved message is the one the model read: later turns see the same numbers.
    saved_message = next(event.content for event in saved.events if event.author == "user")
    assert stamp_of(saved_message)[0]["n"] == 1


def test_an_answer_that_is_the_runs_first_event_counts_the_messages_numbers():
    llm = ScriptedLlm(searches=[None], answers=["Per the plan [1 p.2] and [2]."], seen=[])
    (events,), saved = scenario(llm, [[types.Part(text="Read it"), pdf("plan.pdf")]])
    assert metadata(events, wire_names.CITATIONS) == [{"used": [1], "invented": [2]}]
    assert saved is not None and saved.state[wire_names.SOURCE_KEYS] == ["file:plan.pdf"]


def test_a_message_without_files_or_with_a_failing_extractor_is_left_alone():
    llm = ScriptedLlm(searches=[None, None], answers=["Hi.", "Hi again."], seen=[])
    (one, two), saved = scenario(llm, [[types.Part(text="Hello")], [types.Part(text="Again"), pdf("x.pdf")]], extractors=(broken,))
    assert [part.text for part in llm.seen[0][-1].parts or []] == ["Hello"]
    assert metadata(one + two, wire_names.MESSAGE_SOURCES) == []
    assert saved is not None and wire_names.SOURCE_KEYS not in saved.state
