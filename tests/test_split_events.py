"""A model call that saved files reaches a run's readers once: driven through ADK's own
/run_sse, which sends such an event in two halves (runs/split_events.py)."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import LlmAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.apps import App
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.cli.utils.base_agent_loader import BaseAgentLoader
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types

from harness.runs.driver import RunStart, drive_run
from harness.runs.registry import Run
from harness.runs.split_events import SplitEvents

APP = "split_app"


class _OneAnswer(BaseLlm):
    model: str = "scripted"

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(text="done")]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=1000, candidates_token_count=10, total_token_count=1010
            ),
            custom_metadata={"cost_usd": 0.01},
            model_version="scripted-1",
            finish_reason=types.FinishReason.STOP,
        )


async def _save_before_the_call(callback_context: CallbackContext, llm_request: LlmRequest) -> None:
    # What masking older results does: files saved in the step of the model call.
    await callback_context.save_artifact("kept.txt", types.Part(text="a result"))


class _Loader(BaseAgentLoader):
    def load_agent(self, agent_name: str) -> App:
        agent = LlmAgent(name="agent", model=_OneAnswer(), before_model_callback=_save_before_the_call)
        return App(name=APP, root_agent=agent)

    def list_agents(self) -> list[str]:
        return [APP]


def _events(run: Run) -> list[dict[str, Any]]:
    return [json.loads(frame.removeprefix("data: ")) for frame in run.frames if frame.startswith("data: {")]


def _driven() -> list[dict[str, Any]]:
    async def go() -> list[dict[str, Any]]:
        app = get_fast_api_app(
            agents_dir=".", agent_loader=_Loader(), web=False,
            session_service_uri="memory://", artifact_service_uri="memory://",
            use_local_storage=False, auto_create_session=True,
        )
        run = Run(id="r1")
        body = json.dumps({
            "app_name": APP, "user_id": "u1", "session_id": "s1",
            "new_message": {"role": "user", "parts": [{"text": "go"}]},
        }).encode()
        await drive_run(app, run, body, [], RunStart())
        return _events(run)

    return asyncio.run(go())


def test_adk_sends_the_call_twice_without_the_trim(monkeypatch):
    monkeypatch.setattr(SplitEvents, "frame", lambda self, frame: frame)
    events = _driven()
    with_usage = [event for event in events if "usageMetadata" in event]
    assert len(with_usage) == 2
    assert with_usage[0]["id"] == with_usage[1]["id"]


def test_the_call_reaches_readers_once_and_the_files_still_arrive():
    events = _driven()
    with_usage = [event for event in events if "usageMetadata" in event]
    assert len(with_usage) == 1
    assert with_usage[0]["content"]["parts"][0]["text"] == "done"
    assert with_usage[0]["customMetadata"] == {"cost_usd": 0.01}

    second = [event for event in events if event["id"] == with_usage[0]["id"] and "content" not in event]
    assert len(second) == 1
    assert second[0]["actions"]["artifactDelta"] == {"kept.txt": 0}
    assert second[0]["author"] == "agent"
    assert second[0]["invocationId"] == with_usage[0]["invocationId"]
    assert not {"customMetadata", "modelVersion", "finishReason"} & second[0].keys()


def _frame(event: dict[str, Any]) -> str:
    return "data: " + json.dumps(event, separators=(",", ":"))


def test_only_a_content_less_copy_of_the_event_just_sent_is_trimmed():
    usage = {"promptTokenCount": 5}
    delta = {"artifactDelta": {"f": 0}}
    content = {"role": "model", "parts": [{"text": "x"}]}
    split = SplitEvents()
    first = _frame({"id": "e1", "content": content, "actions": {}, "usageMetadata": usage})
    assert split.frame(first) == first
    # A frame without an id (the harness's own) between the halves changes nothing.
    own = 'data: {"test_usage":{"recorded":true}}'
    assert split.frame(own) == own
    assert json.loads(split.frame(_frame({"id": "e1", "actions": delta, "usageMetadata": usage}))[6:]) == {
        "id": "e1", "actions": delta,
    }
    # A content-less event of its own, with a different id, keeps its usage.
    other = _frame({"id": "e2", "actions": delta, "usageMetadata": usage})
    assert split.frame(other) == other
    # Text that isn't an event passes as it came.
    assert split.frame("data: not json") == "data: not json"
    assert split.frame(": keep-alive") == ": keep-alive"
