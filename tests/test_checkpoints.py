"""Advisor checkpoints through a real ADK run (docs/tools.md, "Advisor checkpoints").

The agent's model is scripted and the advisor is a fake LiteLLM client behind ADK's own
``ModelConsultTool``, so its budgets are the real ones. A heavy turn gets a plan and a
review; a light turn gets neither; a spent budget or an unreachable advisor leaves the
turn as it would have been; a replay of a finished run consults nothing more, and each
checkpoint's call is metered under an id its trigger fixes."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, contextmanager
from typing import Any, AsyncGenerator, ClassVar, Optional

from google.adk.agents import LlmAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import RunConfig
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.models.lite_llm import LiteLLMClient
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types
from litellm import ModelResponse

from harness.checkpoints import (
    CHECKPOINT_KEY,
    Checkpoint,
    CheckpointSettings,
    TurnSoFar,
)
from harness.plugins import BadRepliesPlugin, CheckpointPlugin, RunCosts, RunLimits
from harness.replies.agent_note import NOTE_CALL
from harness.tools import Advisor, AdvisorToolset, ConsultHooks, ConsultSettings

CHECKLIST = "- every figure comes from code output\n- limitations come first"
DECKS: list[str] = []


def read_file(name: str) -> dict:
    """Reads an input file."""
    return {"name": name, "text": "region,sales\nnorth,10\nnorth,10\nsouth,32"}


def lookup(query: str) -> dict:
    """Looks a fact up."""
    return {"answer": "Paris"}


def make_deck(title: str) -> dict:
    """Makes a deck and hands it to the person."""
    DECKS.append(title)
    return {"made": title}


def is_heavy(turn: TurnSoFar) -> bool:
    return any(step.name in ("read_file", "make_deck") for step in turn.steps)


class Advice(LiteLLMClient):
    """The advisor: every request it gets, and an answer or a failure."""

    requests: ClassVar[list[str]] = []
    fails: ClassVar[bool] = False

    async def acompletion(
        self, model: Any, messages: Any, tools: Any, **kwargs: Any
    ) -> ModelResponse:
        Advice.requests.append(str(messages))
        if Advice.fails:
            raise RuntimeError("advisor down")
        return ModelResponse(
            model=model,
            choices=[
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": f"advice {len(Advice.requests)}"},
                }
            ],
            usage={"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        )


class Route:
    reachable: ClassVar[bool] = True

    def target(self, advisor: Advisor, state: Any) -> str:
        return advisor.model

    def open(self, advisor: Advisor, state: Any):
        return contextmanager(lambda: iter([None]))() if Route.reachable else None


class Meter:
    calls: ClassVar[list[Optional[str]]] = []

    def __init__(self, advisor: Advisor, call_id: Optional[str]) -> None:
        Meter.calls.append(call_id)

    @asynccontextmanager
    async def alone(self):
        yield

    @contextmanager
    def recorded(self):
        yield lambda result: {"cost_usd": 0.5}


def _call(call_id: str, tool: str, **args: Any) -> LlmResponse:
    part = types.Part(function_call=types.FunctionCall(id=call_id, name=tool, args=args))
    return LlmResponse(content=types.Content(role="model", parts=[part]))


def _text(text: str) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=[types.Part(text=text)]))


class Scripted(BaseLlm):
    model: str = "scripted"
    script: ClassVar[list[LlmResponse]] = []
    requests: ClassVar[list[LlmRequest]] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        Scripted.requests.append(llm_request.model_copy(deep=True))
        index = len(Scripted.requests) - 1
        yield Scripted.script[index] if index < len(Scripted.script) else _text("done")


SETTINGS = ConsultSettings(
    max_uses=2,
    session_max_uses=5,
    max_output_tokens=500,
    max_context_chars=20_000,
    timeout_seconds=5,
)


def _advisor() -> AdvisorToolset:
    return AdvisorToolset(
        SETTINGS,
        ConsultHooks(
            name="model_consult",
            advisor_of=lambda state: Advisor(model="strong"),
            client=Advice,
            route=Route(),
            meter=Meter,
        ),
    )


def _settings(**changes: Any) -> CheckpointSettings:
    return CheckpointSettings(
        review_checklist=CHECKLIST, deliverables=frozenset({"make_deck"}), **changes
    )


def _run(
    script: list[LlmResponse],
    *,
    state: Optional[dict] = None,
    settings: Optional[CheckpointSettings] = None,
    limits: Optional[RunLimits] = None,
) -> tuple[InMemoryRunner, Any]:
    DECKS.clear()
    Advice.requests, Meter.calls, Scripted.requests, Scripted.script = [], [], [], script
    advisor = _advisor()
    agent = LlmAgent(
        name="agent",
        model=Scripted(),
        tools=[FunctionTool(read_file), FunctionTool(lookup), FunctionTool(make_deck), advisor],
    )
    plugin = CheckpointPlugin(advisor, settings or _settings(), is_heavy, limits=limits)
    plugins = [*([limits] if limits else []), BadRepliesPlugin(), plugin]
    runner = InMemoryRunner(app=App(name="probe", root_agent=agent, plugins=plugins))

    async def go() -> Any:
        session = await runner.session_service.create_session(
            app_name="probe", user_id="u", state=state or {}
        )
        async for _ in runner.run_async(
            user_id="u",
            session_id=session.id,
            new_message=types.Content(
                role="user", parts=[types.Part(text="Report total sales from the file")]
            ),
        ):
            pass
        return await runner.session_service.get_session(
            app_name="probe", user_id="u", session_id=session.id
        )

    return runner, asyncio.run(go())


def _responses(session: Any) -> dict[str, Any]:
    return {
        part.function_response.id: part.function_response.response
        for event in session.events
        for part in event.content.parts or []
        if part.function_response is not None
    }


def _sent_text(request: LlmRequest) -> str:
    return "\n".join(
        part.text or "" for content in request.contents for part in content.parts or []
    )


def test_a_heavy_turn_with_a_deliverable_gets_a_plan_and_a_review_before_it_is_handed_over():
    _, session = _run(
        [
            _call("read-1", "read_file", name="sales.csv"),
            _call("deck-1", "make_deck", title="Sales: 52"),
            _call("deck-2", "make_deck", title="Sales: 42"),
            _text("Here is the deck."),
        ]
    )

    answers = _responses(session)
    plan = answers["read-1"][CHECKPOINT_KEY]
    review = answers["deck-1"]
    assert plan["point"] == "plan" and plan["guidance"] == "advice 1"
    assert answers["read-1"]["text"].startswith("region,sales")
    assert (
        review[CHECKPOINT_KEY]["point"] == "review"
        and review[CHECKPOINT_KEY]["guidance"] == "advice 2"
    )
    assert review["status"] == "held_for_review"
    assert DECKS == ["Sales: 42"] and answers["deck-2"] == {"made": "Sales: 42"}
    run_id = session.events[-1].invocation_id
    assert Meter.calls == [f"{run_id}:plan", f"{run_id}:review"]
    assert "region,sales" in Advice.requests[0] and "every figure comes from code output" in Advice.requests[1]
    assert "Sales: 52" in Advice.requests[1]
    assert len(Scripted.requests) == 4


def test_a_heavy_turn_without_a_deliverable_has_its_answer_reviewed_and_the_loop_goes_on():
    _, session = _run(
        [
            _call("read-1", "read_file", name="sales.csv"),
            _text("Total sales: 52."),
            _text("Correction: total sales are 42 after removing a duplicate row."),
        ]
    )

    assert len(Advice.requests) == 2 and "Total sales: 52." in Advice.requests[1]
    assert "every figure comes from code output" in Advice.requests[1]
    assert [call.split(":")[-1] for call in Meter.calls] == ["plan", "review"]
    last = Scripted.requests[-1]
    assert "advice 2" in _sent_text(last)
    assert all(
        part.function_call is None or part.function_call.name != NOTE_CALL
        for content in last.contents
        for part in content.parts or []
    )
    assert len(Scripted.requests) == 3
    final = [event for event in session.events if event.author == "agent"][-1]
    assert "Correction" in final.content.parts[0].text


def test_a_light_turn_never_consults_and_its_requests_are_untouched():
    _, with_plugin = _run([_call("look-1", "lookup", query="capital"), _text("Paris.")])
    consulted, sent = list(Advice.requests), [_sent_text(r) for r in Scripted.requests]

    assert consulted == [] and Meter.calls == []
    assert len(sent) == 2 and "advice" not in "".join(sent)
    assert CHECKPOINT_KEY not in _responses(with_plugin)["look-1"]


def test_points_left_out_are_not_run():
    _run(
        [_call("read-1", "read_file", name="sales.csv"), _text("Total sales: 42.")],
        settings=_settings(points=frozenset({Checkpoint.REVIEW})),
    )

    assert len(Meter.calls) == 1 and Meter.calls[0].endswith(":review")


def test_a_spent_budget_carries_on_without_a_call():
    _, session = _run(
        [
            _call("read-1", "read_file", name="sales.csv"),
            _call("deck-1", "make_deck", title="Sales: 42"),
            _text("Here is the deck."),
        ],
        state={"model_consult:model_consult:session_uses": 5},
    )

    assert Advice.requests == [] and Meter.calls == []
    assert DECKS == ["Sales: 42"] and CHECKPOINT_KEY not in _responses(session)["read-1"]
    assert len(Scripted.requests) == 3


def test_an_unreachable_advisor_carries_on_without_a_call():
    Route.reachable = False
    try:
        _, session = _run(
            [
                _call("read-1", "read_file", name="sales.csv"),
                _text("Total sales: 42."),
            ]
        )
    finally:
        Route.reachable = True

    assert Advice.requests == [] and Meter.calls == []
    assert len(Scripted.requests) == 2
    assert CHECKPOINT_KEY not in _responses(session)["read-1"]


def test_an_advisor_that_fails_carries_on():
    Advice.fails = True
    try:
        _, session = _run(
            [
                _call("read-1", "read_file", name="sales.csv"),
                _call("deck-1", "make_deck", title="Sales: 42"),
                _text("Here is the deck."),
            ]
        )
    finally:
        Advice.fails = False

    assert DECKS == ["Sales: 42"] and len(Scripted.requests) == 3
    assert CHECKPOINT_KEY not in _responses(session)["read-1"]


def test_a_replay_of_a_finished_run_consults_nothing_more():
    runner, session = _run(
        [
            _call("read-1", "read_file", name="sales.csv"),
            _text("Total sales: 52."),
            _text("Checked."),
        ]
    )
    assert len(Meter.calls) == 2
    invocation_id = session.events[-1].invocation_id
    replay = CheckpointPlugin(_advisor(), _settings(), is_heavy)
    agent = runner.agent
    context = ToolContext(
        InvocationContext(
            session_service=runner.session_service,
            invocation_id=invocation_id,
            agent=agent,
            session=session,
            run_config=RunConfig(),
        ),
        function_call_id="read-1",
    )

    async def again() -> None:
        tool = FunctionTool(read_file)
        await replay.after_tool_callback(
            tool=tool,
            tool_args={"name": "sales.csv"},
            tool_context=context,
            result=read_file("sales.csv"),
        )
        await replay.after_model_callback(
            callback_context=context, llm_response=_text("Total sales: 52.")
        )

    asyncio.run(again())

    assert len(Meter.calls) == 2 and len(Advice.requests) == 2


class Limits(RunLimits):
    spent: ClassVar[list[float]] = []

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        Limits.spent.append(self.budget(invocation_context.invocation_id).cost_usd)
        await super().after_run_callback(invocation_context=invocation_context)


def test_each_consultation_counts_towards_the_runs_cost_ceiling():
    costs = RunCosts(cost_of_tool=lambda name, result: result.get("cost_usd", 0.0) if name == "model_consult" else 0.0)
    Limits.spent = []
    _run([_call("read-1", "read_file", name="sales.csv"), _text("Total sales: 52."), _text("Checked.")],
         limits=Limits(max_seconds=600, max_cost_usd=10, max_steps=50, costs=costs))

    assert Limits.spent == [1.0]


def test_deliverables_called_side_by_side_are_all_held_for_the_one_review():
    both = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(id="deck-1", name="make_deck", args={"title": "A"})),
        types.Part(function_call=types.FunctionCall(id="deck-2", name="make_deck", args={"title": "B"})),
    ]))
    _, session = _run([_call("read-1", "read_file", name="sales.csv"), both,
                       _call("deck-3", "make_deck", title="A and B"), _text("Done.")])

    answers = _responses(session)
    assert answers["deck-1"]["status"] == answers["deck-2"]["status"] == "held_for_review"
    assert DECKS == ["A and B"] and len(Meter.calls) == 2


def test_a_deliverable_first_gets_its_review_and_no_plan_after_it():
    _, session = _run([_call("deck-1", "make_deck", title="A"), _call("deck-2", "make_deck", title="A"),
                       _text("Done.")])

    assert [call.split(":")[-1] for call in Meter.calls] == ["review"]
    assert CHECKPOINT_KEY not in _responses(session)["deck-2"] and DECKS == ["A"]


def test_a_reply_cut_at_the_output_limit_is_not_reviewed_as_the_answer():
    cut = LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Total sal")]),
                      finish_reason=types.FinishReason.MAX_TOKENS)
    _run([_call("read-1", "read_file", name="sales.csv"), cut], settings=_settings(points=frozenset({Checkpoint.REVIEW})))

    assert Meter.calls == []


def test_a_resumed_run_counts_what_its_checkpoints_cost_towards_the_ceiling():
    costs = RunCosts(cost_of_tool=lambda name, result: result.get("cost_usd", 0.0) if name == "model_consult" else 0.0)
    runner, session = _run([_call("read-1", "read_file", name="sales.csv"), _text("Total sales: 52."), _text("Checked.")],
                           limits=RunLimits(max_seconds=600, max_cost_usd=10, max_steps=50, costs=costs))
    limits = RunLimits(max_seconds=600, max_cost_usd=10, max_steps=50, costs=costs)
    resumed = CheckpointPlugin(_advisor(), _settings(), is_heavy, limits=limits)
    context = InvocationContext(session_service=runner.session_service, invocation_id=session.events[-1].invocation_id,
                                agent=runner.agent, session=session, run_config=RunConfig())

    async def resume() -> float:
        await limits.before_run_callback(invocation_context=context)
        await resumed.before_run_callback(invocation_context=context)
        return limits.budget(context.invocation_id).cost_usd

    assert asyncio.run(resume()) == 1.0


def test_points_passed_in_one_step_of_parallel_calls_are_all_kept():
    side_by_side = LlmResponse(content=types.Content(role="model", parts=[
        types.Part(function_call=types.FunctionCall(id="read-1", name="read_file", args={"name": "sales.csv"})),
        types.Part(function_call=types.FunctionCall(id="deck-1", name="make_deck", args={"title": "A"})),
    ]))
    _, session = _run([side_by_side, _call("deck-2", "make_deck", title="A"), _text("Done.")])

    run = session.events[-1].invocation_id
    assert sorted(call.split(":")[-1] for call in Meter.calls) == ["plan", "review"]
    assert session.state["advisor_checkpoints:plan"]["run"] == run
    assert session.state["advisor_checkpoints:review"]["run"] == run
