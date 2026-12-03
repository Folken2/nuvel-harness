"""The advisor's guarantees (docs/tools.md, "Advisor"): offered only with an advisor, metered
around the call, merged with what Settle returns. ADK's own consultation is stood in for."""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from types import SimpleNamespace

from google.adk.models.lite_llm import LiteLLMClient
from google.adk.tools.model_consult import ModelConsultTool

from harness.tools import Advisor, AdvisorToolset, ConsultHooks, ConsultSettings
from harness.tools.consult import usage_metadata

SETTINGS = ConsultSettings(max_uses=2, session_max_uses=5, max_output_tokens=2_000,
                           max_context_chars=200_000, timeout_seconds=60)
STRONG = Advisor(model="strong-model", pricing={"input": 1.0})


class Route:
    def __init__(self, reachable: bool = True) -> None:
        self.reachable = reachable
        self.events: list[str] = []

    def target(self, advisor, state):
        return f"{state.get('region', 'default')}/{advisor.model}"

    def open(self, advisor, state):
        if not self.reachable:
            return None

        @contextmanager
        def held():
            self.events.append("route open")
            yield
            self.events.append("route closed")

        return held()


class Meter:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.settled: list[dict] = []

    def __call__(self, advisor, call_id):
        self.events.append(f"meter {advisor.model} {call_id}")
        return self

    @asynccontextmanager
    async def alone(self):
        self.events.append("alone")
        yield
        self.events.append("alone done")

    @contextmanager
    def recorded(self):
        self.events.append("recorded")

        def settle(result):
            self.settled.append(result)
            return {"cost_usd": 0.01}

        yield settle
        self.events.append("recorded done")


def _hooks(route: Route, advisor_of=lambda state: STRONG) -> tuple[ConsultHooks, Meter]:
    meter = Meter(route.events)
    return ConsultHooks(name="model_consult", advisor_of=advisor_of, client=LiteLLMClient,
                        route=route, meter=meter), meter


def _context(state: dict | None = None):
    return SimpleNamespace(state={} if state is None else state, function_call_id="call-1", invocation_id="run-1")


def test_offered_only_when_the_turn_has_an_advisor():
    with_one = AdvisorToolset(SETTINGS, _hooks(Route())[0])
    without = AdvisorToolset(SETTINGS, _hooks(Route(), advisor_of=lambda state: None)[0])

    async def scenario():
        return await with_one.get_tools(_context()), await without.get_tools(_context()), await with_one.get_tools(None)

    tools, none, no_context = asyncio.run(scenario())

    assert [tool.name for tool in tools] == ["model_consult"]
    assert isinstance(tools[0], ModelConsultTool)
    assert none == no_context == []


def test_one_tool_per_id_the_calls_go_out_under():
    toolset = AdvisorToolset(SETTINGS, _hooks(Route())[0])

    async def scenario():
        a = await toolset.get_tools(_context())
        b = await toolset.get_tools(_context())
        c = await toolset.get_tools(_context({"region": "eu"}))
        return a[0], b[0], c[0]

    a, b, c = asyncio.run(scenario())

    assert a is b and a is not c


def test_every_call_is_metered_and_an_answer_carries_what_settle_returns(monkeypatch):
    async def consulted(self, *, args, tool_context):
        route.events.append("advisor called")
        return {"status": "ok", "advice": "Split the query.", "usage": {"total_tokens": 10}}

    monkeypatch.setattr(ModelConsultTool, "run_async", consulted)
    route = Route()
    hooks, meter = _hooks(route)
    [tool] = asyncio.run(AdvisorToolset(SETTINGS, hooks).get_tools(_context()))

    result = asyncio.run(tool.run_async(args={"question": "How?"}, tool_context=_context()))

    assert result == {"status": "ok", "advice": "Split the query.", "usage": {"total_tokens": 10}, "cost_usd": 0.01}
    assert route.events == [
        "meter strong-model call-1", "alone", "route open", "recorded", "advisor called",
        "recorded done", "route closed", "alone done",
    ]
    assert meter.settled == [{"status": "ok", "advice": "Split the query.", "usage": {"total_tokens": 10}}]


def test_a_failed_consultation_is_settled_but_returned_as_it_came(monkeypatch):
    async def refused(self, *, args, tool_context):
        return {"status": "error", "message": "budget spent"}

    monkeypatch.setattr(ModelConsultTool, "run_async", refused)
    hooks, meter = _hooks(Route())
    [tool] = asyncio.run(AdvisorToolset(SETTINGS, hooks).get_tools(_context()))

    result = asyncio.run(tool.run_async(args={}, tool_context=_context()))

    assert result == {"status": "error", "message": "budget spent"}
    assert len(meter.settled) == 1


def test_an_unreachable_route_tells_the_model_to_go_on_and_calls_nothing(monkeypatch):
    async def never(self, *, args, tool_context):
        raise AssertionError("the advisor was called")

    monkeypatch.setattr(ModelConsultTool, "run_async", never)
    route = Route(reachable=False)
    hooks, _ = _hooks(route)
    [tool] = asyncio.run(AdvisorToolset(SETTINGS, hooks).get_tools(_context()))

    result = asyncio.run(tool.run_async(args={}, tool_context=_context()))

    assert result["status"] == "error" and "Continue with your own best judgment" in result["message"]
    assert route.events == []


def test_usage_metadata_reads_a_results_usage():
    usage = usage_metadata({"usage": {"prompt_tokens": 7, "cached_tokens": 2, "output_tokens": 5,
                                      "thoughts_tokens": 1, "total_tokens": 12}})

    assert (usage.prompt_token_count, usage.cached_content_token_count, usage.candidates_token_count,
            usage.thoughts_token_count, usage.total_token_count) == (7, 2, 5, 1, 12)
    assert usage_metadata({"usage": {"total_tokens": 0}}) is None
    assert usage_metadata({}) is None
