"""The routed LiteLLM client, the run's compaction threshold and the safety ceiling:
what the routing and context pages say they do."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, AsyncGenerator, ClassVar

import litellm
import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.apps.app import EventsCompactionConfig
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.models import lite_llm
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness import wire_names
from harness.context.window import FLOOR_SHARE, WindowSettings, threshold_for, window_of
from harness.plugins.context_budget import ContextBudgetPlugin
from harness.plugins.limits import RunLimits
from harness.routing import retry_policy
from harness.routing.client import ClientSettings, KeyedLiteLLMClient
from harness.routing.turn_route import TurnRoute, routed

# --- context/window.py ---------------------------------------------------------------


def test_a_window_arrives_as_a_positive_whole_number_or_not_at_all():
    assert window_of(128_000) == 128_000 and window_of(1.9) == 1
    assert [window_of(v) for v in (0, -5, True, "128000", None, 0.5)] == [None] * 6


def test_the_threshold_is_a_share_of_the_window_under_a_ceiling_lifted_by_a_floor():
    settings = WindowSettings(fraction=0.5, ceiling=150_000, floor=24_000)
    assert threshold_for(200_000, settings, fixed=90_000) == 100_000  # the share
    assert threshold_for(1_000_000, settings, fixed=90_000) == 150_000  # the ceiling
    assert threshold_for(32_000, settings, fixed=90_000) == 24_000  # lifted by the floor
    # The floor never lifts past FLOOR_SHARE of the window, which keeps room for the reply.
    assert threshold_for(20_000, settings, fixed=90_000) == int(20_000 * FLOOR_SHARE)
    # Unknown window, or a fraction of 0: the fixed number.
    assert threshold_for(None, settings, fixed=90_000) == 90_000
    assert threshold_for(200_000, WindowSettings(fraction=0, ceiling=1), fixed=90_000) == 90_000


# --- plugins/context_budget.py --------------------------------------------------------


def _invocation(config: EventsCompactionConfig | None, window: int | None) -> SimpleNamespace:
    return SimpleNamespace(
        events_compaction_config=config,
        session=SimpleNamespace(state={"window": window}),
        invocation_id="inv",
    )


def _budget() -> ContextBudgetPlugin:
    return ContextBudgetPlugin(lambda state: window_of(state.get("window")), WindowSettings(0.5, 150_000))


def test_a_run_gets_its_own_copy_of_the_config_with_its_models_threshold():
    shared = EventsCompactionConfig(compaction_interval=10, overlap_size=2, token_threshold=90_000, event_retention_size=5)
    invocation = _invocation(shared, 64_000)
    asyncio.run(_budget().before_run_callback(invocation_context=invocation))  # type: ignore[arg-type]
    assert invocation.events_compaction_config.token_threshold == 32_000
    assert shared.token_threshold == 90_000  # the app's config is shared: untouched


def test_without_compaction_or_a_token_threshold_nothing_changes():
    for config in (None, EventsCompactionConfig(compaction_interval=10, overlap_size=2)):
        invocation = _invocation(config, 64_000)
        asyncio.run(_budget().before_run_callback(invocation_context=invocation))  # type: ignore[arg-type]
        assert invocation.events_compaction_config is config


# --- plugins/limits.py (RunLimits) ----------------------------------------------------

STEPS: list[int] = []


def step() -> dict:
    """Takes one step."""
    STEPS.append(1)
    return {"ok": True}


class Stepper(BaseLlm):
    """Calls ``step`` for ever; says so when tool calls are off."""

    model: str = "stepper"
    requests: ClassVar[list[LlmRequest]] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        Stepper.requests.append(llm_request.model_copy(deep=True))
        tools_off = llm_request.config is not None and llm_request.config.tool_config is not None
        if tools_off or not (llm_request.config and llm_request.config.tools):
            part = types.Part(text="Here is where I got to.")
        else:
            part = types.Part(function_call=types.FunctionCall(id=f"s{len(STEPS)}", name="step", args={}))
        yield LlmResponse(content=types.Content(role="model", parts=[part]))


def _run_limited(**limits: Any) -> list:
    STEPS.clear()
    Stepper.requests = []
    runner = InMemoryRunner(
        app=App(
            name="probe",
            root_agent=LlmAgent(name="probe", model=Stepper(), tools=[FunctionTool(step)]),
            plugins=[RunLimits(max_seconds=600, max_cost_usd=10, **limits)],
        )
    )

    async def go() -> list:
        session = await runner.session_service.create_session(app_name="probe", user_id="u")
        async for _ in runner.run_async(
            user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[types.Part(text="go")])
        ):
            pass
        stored = await runner.session_service.get_session(app_name="probe", user_id="u", session_id=session.id)
        return stored.events if stored else []

    return asyncio.run(asyncio.wait_for(go(), timeout=30))


def _paused(events: list) -> list:
    return [e for e in events if wire_names.PAUSED in (e.custom_metadata or {})]


def test_a_run_at_its_step_ceiling_ends_paused_not_failed():
    events = _run_limited(max_steps=4)
    # Model call, tool call, model call, tool call: four steps, then no more calls.
    assert len(STEPS) == 2
    assert len(_paused(events)) == 1


def test_with_a_last_call_the_model_says_where_it_got_to_and_that_reply_carries_the_pause():
    events = _run_limited(max_steps=4, last_call_tokens=200)
    paused = _paused(events)
    assert len(paused) == 1
    texts = [p.text for p in (paused[0].content.parts if paused[0].content else None) or [] if p.text]
    assert texts and "got to" in texts[0]
    assert len(STEPS) == 2


# --- routing/client.py (KeyedLiteLLMClient) -------------------------------------------

SETTINGS = ClientSettings(
    retry=retry_policy.Settings(retries=1, first_wait=0.0, max_wait=0.0),
    retry_budget_seconds=0.0,
    overflow_kept_steps=2,
)


class Sent:
    calls: list[dict[str, Any]] = []


def _provider(*outcomes: Any):
    """A stand-in for litellm.acompletion: each request takes the next outcome."""
    queue = list(outcomes)

    async def fake(**kwargs: Any) -> Any:
        Sent.calls.append(kwargs)
        outcome = queue.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return outcome(kwargs)
        return outcome

    return fake


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch):
    Sent.calls = []

    def use(*outcomes: Any) -> None:
        fake = _provider(*outcomes)
        # ADK's client imports LiteLLM lazily and binds its acompletion then: both names.
        monkeypatch.setattr(litellm, "acompletion", fake)
        monkeypatch.setattr(lite_llm, "acompletion", fake)

    return use


def _refused() -> BaseException:
    return litellm.AuthenticationError(message="bad key", llm_provider="openai", model="openai/m")


def test_the_turns_key_goes_with_the_request_and_a_refusal_falls_back_to_the_router(provider):
    provider(_refused(), "answer")
    client = KeyedLiteLLMClient(lambda: SETTINGS)

    async def go() -> Any:
        with routed(TurnRoute(api_key="maker-key", fallback_model="openrouter/m", fallback_key="router-key")):
            return await client.acompletion("openai/m", [], None)

    assert asyncio.run(go()) == "answer"
    assert [(c["model"], c.get("api_key")) for c in Sent.calls] == [("openai/m", "maker-key"), ("openrouter/m", "router-key")]
    assert all(c["max_retries"] == 0 and c["_skip_mcp_handler"] for c in Sent.calls)


def test_with_no_route_the_call_goes_once_without_a_key_of_ours(provider):
    provider("answer")
    assert asyncio.run(KeyedLiteLLMClient(lambda: SETTINGS).acompletion("m", [], None)) == "answer"
    assert len(Sent.calls) == 1 and "api_key" not in Sent.calls[0]


def test_a_refusal_with_nowhere_to_fall_back_is_raised(provider):
    provider(_refused())
    with pytest.raises(litellm.AuthenticationError):
        asyncio.run(KeyedLiteLLMClient(lambda: SETTINGS).acompletion("m", [], None))


def test_a_preference_the_api_refuses_is_dropped_never_failing_the_call(provider):
    unsupported = litellm.UnsupportedParamsError(message="no effort", llm_provider="m", model="m")
    provider(unsupported, "answer")
    client = KeyedLiteLLMClient(lambda: SETTINGS, preferences=[lambda model: {"reasoning_effort": "minimal"}])
    assert asyncio.run(client.acompletion("m", [], None)) == "answer"
    assert Sent.calls[0]["reasoning_effort"] == "minimal"
    assert "reasoning_effort" not in Sent.calls[1]


def test_call_transforms_see_the_asked_model_and_request_transforms_each_target(provider):
    provider(_refused(), "answer")
    seen: list[tuple[str, str]] = []

    def call_t(model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        seen.append(("call", model))
        return kwargs

    def request_t(model: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        seen.append(("request", model))
        return {**kwargs, "tagged": model}

    client = KeyedLiteLLMClient(lambda: SETTINGS, call_transforms=[call_t], request_transforms=[request_t])

    async def go() -> Any:
        with routed(TurnRoute(api_key="k", fallback_model="openrouter/m")):
            return await client.acompletion("openai/m", [], None)

    asyncio.run(go())
    assert seen == [("call", "openai/m"), ("request", "openai/m"), ("request", "openrouter/m")]
    assert [c["tagged"] for c in Sent.calls] == ["openai/m", "openrouter/m"]
    assert "api_key" not in Sent.calls[1]  # no router key stored: the service's own


def test_a_request_timeout_is_set_unless_the_call_names_one(provider):
    provider("a", "b")
    timed = ClientSettings(retry=SETTINGS.retry, retry_budget_seconds=0, overflow_kept_steps=2, request_timeout_seconds=30)
    client = KeyedLiteLLMClient(lambda: timed)
    asyncio.run(client.acompletion("m", [], None))
    asyncio.run(client.acompletion("m", [], None, timeout=5))
    assert [c["timeout"] for c in Sent.calls] == [30, 5]
