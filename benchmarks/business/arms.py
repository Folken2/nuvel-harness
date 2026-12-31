"""The agents the benchmark compares, on the same apps, instruction and model.

- ``plain``: ADK as it comes. Every tool declared, nothing around the loop.
- ``cached``: the same with ADK's own prompt cache switch on. For a strong model that is
  the figure to reach, without paying for every prompt whole.
- ``harness``: ADK as a product assembles it with this package.
- ``tables``: the same with ``harness.tables``, so a list can be collected and queried.
"""

from __future__ import annotations

import functools
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Optional

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.models.lite_llm import LiteLlm, LiteLLMClient
from google.adk.tools import ToolContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset

from harness import wire_names
from harness.context import (
    CompactionSettings,
    MaskSettings,
    PromptCacheSettings,
    ReminderSettings,
    WindowSettings,
    events_compaction,
    prompt_cache,
)
from harness.files import FileLayout, FilesRule, set_layout, set_rule
from harness.files import layout as file_layout
from harness.plugins import (
    BadRepliesPlugin,
    CacheUsagePlugin,
    ContextBudgetPlugin,
    LoopGuardPlugin,
    LoopPausePlugin,
    OldResultsPlugin,
    PlanFieldPlugin,
    PrefixWatchPlugin,
    ProgressReminderPlugin,
    RunLimits,
    RunMeterPlugin,
    ToolResultLimitPlugin,
)
from harness.routing import AskAgainLiteLlm, ClientSettings, KeyedLiteLLMClient, retry_policy
from harness.runs import LoopSettings, MeterSettings, loop_guard
from harness.tools import DescribedTool, plan_tools
from harness.tools.gateway import ToolGateway

try:  # A commit from before the tables, measured with check.py --against, runs without that arm.
    from harness.tables import TableToolset
except ImportError:
    TableToolset = None  # type: ignore[assignment,misc]

APP = "business"
READER = "read_document"
WINDOW_TOKENS = 1_000_000
MAX_STEPS = 400
MAX_SECONDS = 600
CHUNK_CHARS = 12_000

INSTRUCTION = """You work for a company's finance and operations teams, through its own apps.

Today is 2026-06-30. Work from what the apps return, never from memory or a guess. The company's rules are in its wiki. Lists come a page at \
a time: a total is right only when every page was counted.

Do the whole task before you answer; nobody is there to answer a question. End your final answer with one line holding the asked values as JSON:
RESULT: {"key": value}"""

wire_names.use_namespace("bench")
set_layout(FileLayout(original="original/", output="output/", reading="markdown/", tool_results="tool-results/", pages="app-pages/"))
set_rule(FilesRule(enabled=lambda: True, in_conversation=lambda state: True))


@dataclass
class ModelCall:
    """One request as the wire saw it."""

    first_chunk: Optional[float] = None
    first_answer: Optional[float] = None
    seconds: float = 0.0
    prompt: int = 0
    cached: int = 0
    output: int = 0
    cost: float = 0.0
    provider: str = ""


@dataclass
class Wire:
    """Every request of one conversation."""

    calls: list[ModelCall] = field(default_factory=list)


def _usage_of(chunk: Any, call: ModelCall) -> None:
    usage = getattr(chunk, "usage", None)
    call.provider = getattr(chunk, "provider", None) or call.provider
    if usage is None:
        return
    details = getattr(usage, "prompt_tokens_details", None)
    call.prompt = getattr(usage, "prompt_tokens", 0) or call.prompt
    call.output = getattr(usage, "completion_tokens", 0) or call.output
    call.cached = (getattr(details, "cached_tokens", 0) or 0) or call.cached
    call.cost = (getattr(usage, "cost", 0) or 0) or call.cost


class _Watched:
    """A stream read through, with when each thing came written down."""

    def __init__(self, stream: Any, call: ModelCall, started: float) -> None:
        self._stream, self._call, self._started = stream, call, started

    def __aiter__(self) -> "_Watched":
        return self

    async def __anext__(self) -> Any:
        call = self._call
        try:
            chunk = await self._stream.__anext__()
        except StopAsyncIteration:
            call.seconds = time.perf_counter() - self._started
            raise
        passed = time.perf_counter() - self._started
        delta = chunk.choices[0].delta if getattr(chunk, "choices", None) else None
        if delta is not None:
            answered = bool(getattr(delta, "content", None) or getattr(delta, "tool_calls", None))
            if call.first_chunk is None and (answered or getattr(delta, "reasoning_content", None)):
                call.first_chunk = passed
            if call.first_answer is None and answered:
                call.first_answer = passed
        _usage_of(chunk, call)
        call.seconds = passed
        return chunk

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class WatchedClient(LiteLLMClient):
    """Any LiteLLM client, timed from the request to the stream's end."""

    def __init__(self, inner: LiteLLMClient, wire: Wire) -> None:
        super().__init__()
        self._inner, self._wire = inner, wire

    async def acompletion(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        call, started = ModelCall(), time.perf_counter()
        self._wire.calls.append(call)
        response = await self._inner.acompletion(model, messages, tools, **kwargs)
        if kwargs.get("stream"):
            return _Watched(response, call, started)
        call.seconds = time.perf_counter() - started
        _usage_of(response, call)
        return response


def _model(name: str, wire: Wire, client: LiteLLMClient, extra: dict[str, Any], made: Callable[..., LiteLlm] = LiteLlm) -> LiteLlm:
    # The router's own price for each call comes with its usage.
    return made(model=name, llm_client=WatchedClient(client, wire), extra_body={"usage": {"include": True}, **extra})


Build = Callable[[str, Wire, list[BaseTool]], App]


def plain(name: str, wire: Wire, tools: list[BaseTool]) -> App:
    agent = LlmAgent(name="assistant", model=_model(name, wire, LiteLLMClient(), {}), instruction=INSTRUCTION, tools=list(tools))
    return App(name=APP, root_agent=agent)


def cached(name: str, wire: Wire, tools: list[BaseTool]) -> App:
    agent = LlmAgent(
        name="assistant", model=_model(name, wire, LiteLLMClient(), {"session_id": uuid.uuid4().hex}), instruction=INSTRUCTION, tools=list(tools)
    )
    return App(name=APP, root_agent=agent, context_cache_config=prompt_cache.prompt_cache(PromptCacheSettings(min_tokens=1024, ttl_seconds=300)))


class _Apps(BaseToolset):
    def __init__(self, tools: list[BaseTool]) -> None:
        super().__init__()
        self._tools = tools

    async def get_tools(self, readonly_context: Any = None) -> list[BaseTool]:
        return list(self._tools)


async def read_document(name: str, tool_context: ToolContext, start: int = 0, query: str = "") -> dict[str, Any]:
    """Reads a file saved in this conversation, a chunk at a time.

    Args:
        name: The file's name, as a note or a cut result gave it.
        start: The character to start reading at.
        query: Words to find in the file; reading starts at the first place they are.
    """
    part = await tool_context.load_artifact(file_layout.layout().reading_of(name))
    if part is None or part.text is None:
        return {"error": "There is no such file."}
    if query:
        start = max(0, part.text.lower().find(query.lower()) - 200)
    return {"name": name, "start": start, "characters": len(part.text), "text": part.text[start : start + CHUNK_CHARS]}


CLIENT = ClientSettings(
    retry=retry_policy.Settings(retries=3, first_wait=1.0, max_wait=20.0),
    retry_budget_seconds=60,
    overflow_kept_steps=2,
    request_timeout_seconds=120,
    # A scripted model answers at once: short, so the fault that says nothing costs little.
    quiet_stream_seconds=3,
    lean_tool_results=True,
)
_LOOPS = LoopSettings(note_at=3, stop_at=5)


def harness(name: str, wire: Wire, tools: list[BaseTool], *, tables: bool = False) -> App:
    # One session, one endpoint of the router: what a product sends to keep its cache warm.
    session = {"session_id": uuid.uuid4().hex}

    def model() -> LiteLlm:
        asks_again = functools.partial(AskAgainLiteLlm, ask_again=lambda: CLIENT.retry)
        return _model(name, wire, KeyedLiteLLMClient(lambda: CLIENT), session, asks_again)

    gateway = ToolGateway(threshold_tokens=1, pinned=[])
    apps = _Apps(tools)
    # Every tool here says whether it only reads; a product has its approval policy to ask.
    extra = [TableToolset([apps], may_collect=lambda tool, arguments: getattr(tool, "read_only", False))] if tables else []
    limits = RunLimits(max_seconds=MAX_SECONDS, max_cost_usd=5.0, max_steps=MAX_STEPS)
    agent = LlmAgent(
        name="assistant",
        model=model(),
        instruction=INSTRUCTION,
        tools=[DescribedTool(read_document), *plan_tools(), *extra, gateway.defer(apps), gateway.toolset],
    )
    return App(
        name=APP,
        root_agent=agent,
        # The order docs/plugins.md gives.
        plugins=[
            limits,
            LoopPausePlugin(_LOOPS),
            ContextBudgetPlugin(lambda state: WINDOW_TOKENS, WindowSettings(fraction=0.5, ceiling=200_000, floor=32_000)),
            OldResultsPlugin(MaskSettings(trigger=0.7, protect=0.3, min_saving=0.1), reader=READER, fallback_threshold=200_000),
            PlanFieldPlugin(),
            gateway.plugin(),
            BadRepliesPlugin(notes={loop_guard.KIND: loop_guard.NOTE}),
            LoopGuardPlugin(_LOOPS),
            CacheUsagePlugin(),
            ProgressReminderPlugin(ReminderSettings()),
            PrefixWatchPlugin(),
            RunMeterPlugin(limits, MeterSettings(show=frozenset({"steps"}))),
            ToolResultLimitPlugin(80_000, reader=READER),
        ],
        events_compaction_config=events_compaction(CompactionSettings(interval=20, overlap=2, token_threshold=200_000, retention=20), model, plan_tool="todo_list"),
        context_cache_config=prompt_cache.prompt_cache(PromptCacheSettings(min_tokens=1024, ttl_seconds=300)),
        resumability_config=ResumabilityConfig(is_resumable=True),
    )


ARMS: dict[str, Build] = {"plain": plain, "cached": cached, "harness": harness}
if TableToolset is not None:
    ARMS["tables"] = functools.partial(harness, tables=True)
