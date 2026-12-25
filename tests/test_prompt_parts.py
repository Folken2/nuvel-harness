"""What fills a prompt: each part measured, and the sizes on the call's ledger row."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator, Iterator
from typing import Any

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.events.event import Event
from google.adk.events.event_actions import EventActions, EventCompaction
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner
from google.genai import types

from harness.billing.pricing import FallbackRates, Rates
from harness.context.prompt_parts import PromptParts, measure, summary_texts
from harness.ledger import MODEL, REGISTRY, Kind, LedgerContext, RequestedModel, RunStart, meter
from harness.ledger.context import set_run_ledger
from harness.ledger.writer import LedgerWriter, install
from harness.plugins import LedgerPlugin, PromptPartsPlugin


def _summary(text: str) -> Event:
    content = types.Content(role="model", parts=[types.Part(text=text)])
    compaction = EventCompaction(start_timestamp=1.0, end_timestamp=2.0, compacted_content=content)
    return Event(author="user", timestamp=3.0, actions=EventActions(compaction=compaction))


def test_each_part_of_a_request_is_measured_by_itself() -> None:
    schema = {"type": "object"}
    request = LlmRequest(
        contents=[
            types.Content(role="model", parts=[types.Part(text="what came before")]),
            types.Content(
                role="user",
                parts=[
                    types.Part(text="hello"),
                    types.Part(inline_data=types.Blob(data=b"x" * 9_000, mime_type="image/png")),
                    types.Part(file_data=types.FileData(file_uri="https://e.test/a.pdf", mime_type="application/pdf")),
                ],
            ),
            types.Content(
                role="model",
                parts=[
                    types.Part(text="hm", thought=True),
                    types.Part(function_call=types.FunctionCall(id="1", name="find", args={"q": "a"})),
                ],
            ),
            types.Content(
                role="user",
                parts=[types.Part(function_response=types.FunctionResponse(id="1", name="find", response={"r": "b"}))],
            ),
        ],
        config=types.GenerateContentConfig(
            system_instruction="Be brief.",
            tools=[
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(name="find", description="Finds.", parameters_json_schema=schema)
                    ]
                )
            ],
        ),
    )

    parts = measure(request, summary_texts([_summary("what came before")]))

    assert parts == PromptParts(
        instruction=len("Be brief."),
        tools=len("find") + len("Finds.") + len('{"type": "object"}'),
        summary=len("what came before"),
        messages=len("hello") + len("hm"),
        tool_use=len("find") + len('{"q": "a"}') + len('{"r": "b"}'),
        images=1,
        files=1,
    )


def test_a_message_is_a_summary_only_when_the_session_says_so() -> None:
    request = LlmRequest(contents=[types.Content(role="model", parts=[types.Part(text="what came before")])])

    assert (measure(request).summary, measure(request).messages) == (0, len("what came before"))


class _Store:
    def __init__(self) -> None:
        self.settled: dict[str, dict[str, Any]] = {}

    async def start(self, values: dict[str, Any]) -> bool:
        return True

    async def settle(self, key: str, values: dict[str, Any]) -> None:
        self.settled[key] = values


class _Prices:
    async def rates(self, litellm_model: str, *, images: bool = False) -> Rates:
        return Rates()

    async def fallback_rates(self) -> FallbackRates:
        return FallbackRates()


class _Model(BaseLlm):
    """Meters its call as the real client does, after another one keyed apart."""

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        usage = types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=1)
        with meter.metering_as(MODEL, call_id="aside", requested=RequestedModel(None, "other")):
            meter.new_call()
            meter.begin_attempt("maker/other")
            meter.finish(LlmResponse(usage_metadata=usage))
            meter.end_call()
        meter.new_call()
        meter.begin_attempt("maker/model")
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="done")]), usage_metadata=usage
        )


@pytest.fixture
def store(monkeypatch: pytest.MonkeyPatch) -> Iterator[_Store]:
    monkeypatch.setattr(REGISTRY, "_kinds", {})
    REGISTRY.add_kind(MODEL, Kind("agent.model_call", "model", "chat", "assistant_response"))
    store = _Store()
    install(LedgerWriter(store, _Prices()))
    yield store
    install(None)
    set_run_ledger(None)


def test_the_turns_own_call_carries_its_parts_to_the_ledger_and_no_text(store: _Store) -> None:
    start = RunStart(context=LedgerContext(interaction_id="i", run_id="r"))
    agent = LlmAgent(name="a", model=_Model(model="m"), instruction="Be very brief.")
    app = App(name="parts", root_agent=agent, plugins=[LedgerPlugin(lambda state: start), PromptPartsPlugin()])

    async def run() -> None:
        runner = InMemoryRunner(app=app)
        session = await runner.session_service.create_session(app_name="parts", user_id="u")
        message = types.Content(role="user", parts=[types.Part(text="a secret question")])
        async for _ in runner.run_async(user_id="u", session_id=session.id, new_message=message):
            pass

    asyncio.run(run())

    own = store.settled["r:model:0:0"]["details"]["prompt_parts"]
    assert own["messages"] == len("a secret question")
    assert own["instruction"] >= len("Be very brief.")
    assert all(isinstance(size, int) for size in own.values())
    # Another call metered inside the turn has a prompt of its own, not measured here.
    assert "prompt_parts" not in store.settled["r:model:aside:0"]["details"]
