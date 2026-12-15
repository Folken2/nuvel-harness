"""Sources through a real ADK run: two parallel calls, then a second turn, on a stored
session. The model reads the numbers, the client reads the records and the check, and
the saved session keeps every number."""

from __future__ import annotations

import asyncio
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
SHARED = "https://shared.test/page"
PAGES = {
    "a": ["https://a.test/1", SHARED],
    "b": ["https://b.test/2"],
    "c": [SHARED, "https://c.test/3"],
}


async def search(query: str) -> dict:
    """Finds pages."""
    # The first call of the pair finishes last.
    await asyncio.sleep(0.05 if query == "a" else 0)
    return {"hits": [{"title": f"About {url}", "url": url} for url in PAGES[query]]}


def web(call: ToolCall) -> list[SourceDraft]:
    if call.name != "search":
        return []
    return [SourceDraft(kind="web", title=hit["title"], url=hit["url"]) for hit in call.result["hits"]]


def calls(*queries: str) -> list[types.Part]:
    return [
        types.Part(function_call=types.FunctionCall(id=f"call-{query}", name="search", args={"query": query}))
        for query in queries
    ]


class ScriptedLlm(BaseLlm):
    """Per turn: calls ``script[turn]``, then answers with ``answers[turn]``."""

    model: str = "scripted"
    script: list = []
    answers: list = []
    seen: list = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        last = llm_request.contents[-1]
        results = [part.function_response.response for part in last.parts or [] if part.function_response]
        self.seen.extend(results)
        turn = sum(1 for content in llm_request.contents if content.role == "user" and any(part.text for part in content.parts or []))
        parts = [types.Part(text=self.answers[turn - 1])] if results else calls(*self.script[turn - 1])
        yield LlmResponse(content=types.Content(role="model", parts=parts))


async def run(runner: Runner, text: str) -> list[Event]:
    message = types.Content(role="user", parts=[types.Part(text=text)])
    return [event async for event in runner.run_async(user_id=USER, session_id=SESSION, new_message=message)]


def _runner(llm: ScriptedLlm) -> tuple[Runner, InMemorySessionService]:
    agent = LlmAgent(name=APP, model=llm, tools=[search])
    sessions = InMemorySessionService()
    return Runner(app=App(name=APP, root_agent=agent, plugins=[SourcesPlugin([web])]), session_service=sessions), sessions


def _two_turns(llm: ScriptedLlm):
    runner, sessions = _runner(llm)

    async def scenario():
        await sessions.create_session(app_name=APP, user_id=USER, session_id=SESSION)
        events = await run(runner, "first")
        after_first = await sessions.get_session(app_name=APP, user_id=USER, session_id=SESSION)
        events += await run(runner, "second")
        saved = await sessions.get_session(app_name=APP, user_id=USER, session_id=SESSION)
        return events, [after_first, saved]

    return asyncio.run(scenario())


def _metadata(events: list[Event], key: str) -> list:
    return [event.custom_metadata[key] for event in events if event.custom_metadata and key in event.custom_metadata]


def test_numbers_reach_the_model_the_client_and_the_saved_session():
    """Numbers follow the order results come back in: the second call of the pair is
    first, and the shared page keeps the number it got from the first call."""
    llm = ScriptedLlm(script=[["a", "b"], ["c"]], answers=["One [1], two [3], three [9].", "Again [3][4]."], seen=[])
    events, (after_first, saved) = _two_turns(llm)

    assert [tuple(entry["n"] for entry in result[CITE_KEY]) for result in llm.seen] == [(2, 3), (1,), (3, 4)]
    assert all(list(result)[0] == CITE_KEY for result in llm.seen)

    by_call = {call_id: records for sent in _metadata(events, wire_names.SOURCES) for call_id, records in sent.items()}
    assert {call_id: [record["id"] for record in records] for call_id, records in by_call.items()} == {
        "call-a": [2, 3],
        "call-b": [1],
        "call-c": [3, 4],
    }
    assert by_call["call-c"][0] == {"id": 3, "kind": "web", "title": f"About {SHARED}", "url": SHARED}

    assert _metadata(events, wire_names.CITATIONS) == [{"used": [1, 3], "invented": [9]}, {"used": [3, 4], "invented": []}]
    # The pair's merged event saved all three, not the shorter list of the call last in order.
    assert after_first is not None and len(after_first.state[wire_names.SOURCE_KEYS]) == 3
    assert saved is not None and len(saved.state[wire_names.SOURCE_KEYS]) == 4
