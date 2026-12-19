"""The two agents the benchmark compares: ADK as it comes, and ADK with the harness.

Both get the same model, the same instruction and the same tools, so what differs between
their scores is what the harness puts around the loop.

The harness's side is what acts on a conversation with tools: the plan, the question for
the person, the repair of bad replies, the loop guard, the run's limits and its meter, the
progress reminder, compaction and the prompt cache (ADK's own switch, which the harness's
stable prompt prefix is built for; it changes what a call costs, never what is sent). Left out, because the benchmark has nothing for them to
work on:

- approval: the benchmark's own policy is the thing being tested, and nobody is there to
  answer the gate;
- the tool gateway: the tools here are the agent's own, a dozen or so, not a person's
  connected servers;
- masking of old results and the result limit: both point the model at a tool that reads a
  saved copy, and this agent has no files;
- routing and retry, the ledger, traces, durable runs, steering and background tasks:
  they change what a run costs to operate or how it survives, not what the agent does.
"""

from __future__ import annotations

from collections.abc import Callable

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.models import BaseLlm
from google.adk.tools.base_tool import BaseTool

from harness import wire_names
from harness.files import FileLayout, set_layout
from harness.files import layout as file_layout


def _name_the_product() -> None:
    """A product names these at its start; the benchmark stands in for one."""
    try:
        wire_names.namespace()
    except RuntimeError:
        wire_names.use_namespace("bench")
    try:
        file_layout.layout()
    except LookupError:
        set_layout(
            FileLayout(
                original="original/",
                output="output/",
                reading="markdown/",
                tool_results="tool-results/",
                pages="app-pages/",
            )
        )


_name_the_product()

from harness.context import (  # noqa: E402
    CompactionSettings,
    PromptCacheSettings,
    ReminderSettings,
    WindowSettings,
    events_compaction,
    prompt_cache,
)
from harness.plugins import (  # noqa: E402
    BadRepliesPlugin,
    CacheUsagePlugin,
    ContextBudgetPlugin,
    LoopGuardPlugin,
    LoopPausePlugin,
    PlanFieldPlugin,
    PrefixWatchPlugin,
    ProgressReminderPlugin,
    RunLimits,
    RunMeterPlugin,
    TurnLogPlugin,
)
from harness.runs import LoopSettings, MeterSettings, loop_guard  # noqa: E402
from harness.tools import ask_tools, plan_tools  # noqa: E402
from harness.tools.ask import TOOL_NAME as ASK_TOOL  # noqa: E402

APP_NAME = "bench"
AGENT_NAME = "assistant"

# The settings a product would give. A turn here is short, so the limits are far away;
# they are a product's all the same, and the meter shows the steps.
COMPACTION = CompactionSettings(interval=8, overlap=2, token_threshold=60_000, retention=20)
WINDOW = WindowSettings(fraction=0.5, ceiling=200_000, floor=32_000)
WINDOW_TOKENS = 200_000
LOOPS = LoopSettings(note_at=3, stop_at=5)
CACHE = PromptCacheSettings(min_tokens=1024, ttl_seconds=300)
MAX_SECONDS = 600
MAX_COST_USD = 5.0
MAX_STEPS = 60

Build = Callable[[list[BaseTool]], App]


def plain_adk(model: Callable[[], BaseLlm], instruction: str) -> Build:
    """ADK as it comes: the tools declared, nothing around the loop."""

    def build(tools: list[BaseTool]) -> App:
        agent = LlmAgent(name=AGENT_NAME, model=model(), instruction=instruction, tools=list(tools))
        return App(name=APP_NAME, root_agent=agent)

    return build


def with_harness(model: Callable[[], BaseLlm], instruction: str) -> Build:
    """The same agent as a product assembles it: the harness's tools and plugins."""

    def build(tools: list[BaseTool]) -> App:
        agent = LlmAgent(
            name=AGENT_NAME,
            model=model(),
            instruction=instruction,
            tools=[*tools, *plan_tools(), *ask_tools()],
        )
        limits = RunLimits(max_seconds=MAX_SECONDS, max_cost_usd=MAX_COST_USD, max_steps=MAX_STEPS)
        return App(
            name=APP_NAME,
            root_agent=agent,
            # The order docs/plugins.md gives.
            plugins=[
                limits,
                LoopPausePlugin(LOOPS),
                ContextBudgetPlugin(lambda state: WINDOW_TOKENS, WINDOW),
                PlanFieldPlugin(),
                BadRepliesPlugin(notes={loop_guard.KIND: loop_guard.NOTE}),
                LoopGuardPlugin(LOOPS, ask_tool=ASK_TOOL),
                CacheUsagePlugin(),
                TurnLogPlugin(),
                ProgressReminderPlugin(ReminderSettings(speaking_tools=frozenset({ASK_TOOL}))),
                PrefixWatchPlugin(),
                # Steps only: this run prices nothing, and the model would read $0.00.
                RunMeterPlugin(limits, MeterSettings(show=frozenset({"steps"}))),
            ],
            events_compaction_config=events_compaction(COMPACTION, model, plan_tool="todo_list"),
            context_cache_config=prompt_cache.prompt_cache(CACHE),
            # ask_person pauses the run; its answer resumes the same one.
            resumability_config=ResumabilityConfig(is_resumable=True),
        )

    return build
