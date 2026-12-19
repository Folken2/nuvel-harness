"""benchmarks/tau_bench: an ADK run whose tools somebody else runs, one step at a time.

A scripted model stands in for a provider, and the test is the driver a benchmark would
be. The benchmark itself is not installed here; the test of its agent class runs only
where it is.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.genai import types

_FOLDER = Path(__file__).resolve().parent.parent / "benchmarks" / "tau_bench"


def _loaded(name: str) -> Any:
    # By its path, under the name its neighbours import it by: a folder of scripts.
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _FOLDER / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


conversation = _loaded("conversation")
assemblies = _loaded("assemblies")
run = _loaded("run")

Call, Said, Conversation = conversation.Call, conversation.Said, conversation.Conversation

LOOKUP = conversation.OutsideTool(
    name="get_order",
    description="Looks an order up.",
    parameters={
        "type": "object",
        "properties": {"order_id": {"type": "string", "description": "The order's id."}},
        "required": ["order_id"],
    },
)
CANCEL = conversation.OutsideTool(
    name="cancel_order",
    description="Cancels an order.",
    parameters={"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
)
USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=100, candidates_token_count=7)


def call(name: str, call_id: str, **args: Any) -> types.Part:
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))


def text(words: str) -> types.Part:
    return types.Part(text=words)


class Scripted(BaseLlm):
    """Answers the nth request with the nth reply, and keeps what it was sent."""

    model: str = "scripted"
    script: list = []
    requests: list = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        # What was sent, not the tools behind it: those hold the conversation going on.
        self.requests.append(
            LlmRequest(
                contents=[content.model_copy(deep=True) for content in llm_request.contents],
                config=llm_request.config.model_copy(deep=True),
            )
        )
        reply = self.script[len(self.requests) - 1]
        if isinstance(reply, Exception):
            raise reply
        yield LlmResponse(content=types.Content(role="model", parts=reply), usage_metadata=USAGE)


def results_sent(request: LlmRequest) -> list[dict]:
    return [
        part.function_response.response or {}
        for content in request.contents
        for part in content.parts or []
        if part.function_response
    ]


def texts_sent(request: LlmRequest) -> list[tuple[str, str]]:
    return [
        (content.role or "", part.text)
        for content in request.contents
        for part in content.parts or []
        if part.text
    ]


def started(script: list, assembly: Any = None, **options: Any) -> tuple[Any, Scripted]:
    llm = Scripted(script=script, requests=[])
    build = (assembly or assemblies.plain_adk)(lambda: llm, "Help the person.")
    return Conversation(build, [LOOKUP, CANCEL], step_seconds=30, **options), llm


def test_a_call_waits_for_the_driver_and_its_result_reaches_the_model():
    talk, llm = started([[call("get_order", "c1", order_id="W1")], [text("It ships on Monday.")]])

    step = talk.say("Where is order W1?")
    assert step == Call(id="c1", name="get_order", arguments={"order_id": "W1"})
    # Nothing ran yet: the model has been asked once, and waits for the result.
    assert len(llm.requests) == 1

    assert talk.answer("c1", {"status": "packed"}) == Said("It ships on Monday.")
    assert results_sent(llm.requests[1]) == [{"status": "packed"}]


def test_the_tools_are_declared_as_the_driver_described_them():
    talk, llm = started([[text("Hello.")]])
    talk.say("Hi")
    declared = {d.name: d for tool in llm.requests[0].config.tools for d in tool.function_declarations}
    assert set(declared) == {"get_order", "cancel_order"}
    assert declared["get_order"].description == "Looks an order up."
    assert declared["get_order"].parameters_json_schema == LOOKUP.parameters


def test_calls_made_side_by_side_reach_the_driver_one_at_a_time():
    talk, llm = started(
        [[call("get_order", "c1", order_id="W1"), call("get_order", "c2", order_id="W2")], [text("Both are packed.")]]
    )
    first = talk.say("Where are W1 and W2?")
    assert isinstance(first, Call)
    second = talk.answer(first.id, {"status": "packed"})
    assert isinstance(second, Call)
    assert {first.id, second.id} == {"c1", "c2"}
    assert talk.answer(second.id, {"status": "packed"}) == Said("Both are packed.")
    assert len(results_sent(llm.requests[1])) == 2


def test_a_second_turn_carries_the_first_and_what_was_said_before_it():
    talk, llm = started(
        [[text("Which order?")], [text("Cancelled.")]], opening=[("model", "Hi! How can I help you today?")]
    )
    assert talk.say("Cancel my order") == Said("Which order?")
    assert talk.say("W1") == Said("Cancelled.")
    assert texts_sent(llm.requests[1]) == [
        ("model", "Hi! How can I help you today?"),
        ("user", "Cancel my order"),
        ("model", "Which order?"),
        ("user", "W1"),
    ]


def test_usage_is_what_the_calls_since_the_last_look_used():
    talk, _ = started([[call("get_order", "c1", order_id="W1")], [text("Packed.")], [text("Bye.")]])
    talk.say("Where is W1?")
    assert talk.take_usage().model_calls == 1
    talk.answer("c1", {"status": "packed"})
    talk.say("Thanks")
    usage = talk.take_usage()
    assert (usage.model_calls, usage.prompt_tokens, usage.completion_tokens) == (2, 200, 14)
    assert talk.take_usage().model_calls == 0


def test_a_run_that_fails_is_the_drivers_error():
    talk, _ = started([RuntimeError("the provider is down")])
    with pytest.raises(conversation.ConversationError, match="the provider is down"):
        talk.say("Hi")


def test_a_result_for_a_call_nobody_made_is_refused():
    talk, _ = started([[call("get_order", "c1", order_id="W1")], [text("Packed.")]])
    talk.say("Where is W1?")
    with pytest.raises(conversation.ConversationError, match="No call 'other'"):
        talk.answer("other", {})
    talk.close()


# --- with the harness around the loop -------------------------------------------------

OPTIONS = [
    {"label": "Refund", "consequence": "The money goes back to the card", "recommended": True},
    {"label": "Exchange", "consequence": "A new one ships this week", "recommended": False},
]


def test_with_the_harness_a_call_reaches_the_driver_without_the_plan():
    plan = [{"content": "Look the order up", "status": "in_progress"}]
    talk, llm = started(
        [[call("get_order", "c1", order_id="W1", todos=plan)], [text("Packed.")]],
        assemblies.with_harness,
        ask_tool=assemblies.ASK_TOOL,
    )
    step = talk.say("Where is W1?")
    # The plan rides on a call and is the harness's: the benchmark's tool never sees it.
    assert step == Call(id="c1", name="get_order", arguments={"order_id": "W1"})
    assert talk.answer("c1", {"status": "packed"}) == Said("Packed.")
    declared = {d.name for tool in llm.requests[0].config.tools for d in tool.function_declarations}
    assert {"get_order", "cancel_order", assemblies.ASK_TOOL} <= declared


def test_a_question_to_the_person_is_a_reply_and_the_next_message_its_answer():
    talk, llm = started(
        [
            [call(assemblies.ASK_TOOL, "q1", question="Refund or exchange?", options=OPTIONS)],
            [call("cancel_order", "c1", order_id="W1")],
            [text("Refunded.")],
        ],
        assemblies.with_harness,
        ask_tool=assemblies.ASK_TOOL,
    )
    asked = talk.say("This arrived broken")
    assert asked == Said(
        "Refund or exchange?\n- Refund: The money goes back to the card\n- Exchange: A new one ships this week"
    )
    step = talk.say("A refund please")
    assert step == Call(id="c1", name="cancel_order", arguments={"order_id": "W1"})
    assert {"answer": "A refund please", "option": None} in results_sent(llm.requests[1])
    assert talk.answer("c1", {"cancelled": True}) == Said("Refunded.")


# --- the table ------------------------------------------------------------------------


def _simulation(reward: float, termination: str = "user_stop", calls: int = 2) -> dict:
    message = {
        "usage": {"prompt_tokens": 1000, "cached_tokens": 600, "completion_tokens": 50, "model_calls": calls},
        "cost": 0.01,
    }
    return {"reward": reward, "termination": termination, "messages": [message, message]}


def test_the_summary_counts_passes_errors_and_what_a_simulation_used():
    figures = run.summary([_simulation(1.0), _simulation(0.0), _simulation(0.0, "max_steps"), _simulation(1.0)])
    assert (figures["simulations"], figures["passed"], figures["errors"]) == (4, 2, 1)
    assert figures["pass_rate"] == 0.5
    assert (figures["agent_messages"], figures["model_calls"], figures["prompt_tokens"]) == (2, 4, 2000)
    assert figures["cached_tokens"] == 1200
    assert figures["cost"] == pytest.approx(0.02)


def test_a_message_without_a_count_is_one_model_call_and_no_price_is_no_cost():
    message = {"usage": {"prompt_tokens": 10, "completion_tokens": 1}, "cost": None}
    figures = run.summary([{"reward": 1.0, "termination": "user_stop", "messages": [message]}])
    assert figures["model_calls"] == 1
    assert figures["cost"] is None
    assert "n/a" in run.table({"plain": figures}, markdown=True)


# --- the benchmark's own agent class, where the benchmark is installed -----------------


def test_the_agent_answers_the_benchmark_one_message_at_a_time(monkeypatch: pytest.MonkeyPatch):
    pytest.importorskip("tau2")
    from tau2.data_model.message import AssistantMessage, ToolMessage, UserMessage
    from tau2.environment.tool import Tool

    agents = _loaded("agents")

    def get_order(order_id: str) -> dict:
        """Looks an order up.

        Args:
            order_id: The order's id.
        """
        return {"status": "packed"}

    llm = Scripted(script=[[call("get_order", "c1", order_id="W1")], [text("It ships on Monday.")]], requests=[])
    monkeypatch.setattr(agents, "LiteLlm", lambda **kwargs: llm)
    agent = agents.AdkAgent([Tool(get_order)], "Be kind.", llm="scripted", harness=False)
    state = agent.get_init_state([AssistantMessage(role="assistant", content="Hi!")])

    asked, state = agent.generate_next_message(UserMessage(role="user", content="Where is W1?"), state)
    assert [(c.id, c.name, c.arguments) for c in asked.tool_calls] == [("c1", "get_order", {"order_id": "W1"})]
    assert asked.content is None and asked.usage["model_calls"] == 1

    said, state = agent.generate_next_message(
        ToolMessage(id="c1", role="tool", content='{"status": "packed"}'), state
    )
    assert (said.content, said.tool_calls) == ("It ships on Monday.", None)
    assert results_sent(llm.requests[1]) == [{"status": "packed"}]
    assert "Be kind." in str(llm.requests[0].config.system_instruction)
    agent.stop()
