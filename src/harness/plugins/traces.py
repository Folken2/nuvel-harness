"""Tells the recorder whose run it is, the versions it works with and what its model calls
cost (logic in ``traces/``). ``create_service`` adds it to every app."""

from __future__ import annotations

import logging
from typing import Any, Optional

from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.run_config import RunConfig
from google.adk.events import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.telemetry.context import ContentCapturingMode, TelemetryConfig
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from opentelemetry import trace

from .. import wire_names
from ..traces.recorder import TracedRun
from ..traces.tracing import Tracing, current_tracing

logger = logging.getLogger(__name__)

LOAD_SKILL = "load_skill"


class TracePlugin(BasePlugin):
    """Returns nothing from any callback, so it changes nothing wherever it stands."""

    def __init__(self, name: str = "traces") -> None:
        super().__init__(name=name)

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> None:
        tracing = current_tracing()
        if tracing is None:
            return None
        try:
            await self._begin(tracing, invocation_context)
        except Exception:  # noqa: BLE001 - a run is worth more than its trace
            logger.exception("a run goes without its trace")
        return None

    async def _begin(self, tracing: Tracing, context: InvocationContext) -> None:
        owner = tracing.options.owner(context)
        if owner is None:
            return
        run = TracedRun(owner)
        run.use(await tracing.options.versions(context))
        tracing.recorder.begin_run(run)
        # Only to keep: a run whose spans are just sent on says no more than it did.
        if tracing.options.text and tracing.writer is not None:
            config = context.run_config or RunConfig()
            telemetry = config.telemetry or TelemetryConfig()
            capture = {"capture_message_content": ContentCapturingMode.SPAN_ONLY}
            context.run_config = config.model_copy(update={"telemetry": telemetry.model_copy(update=capture)})

    async def on_event_callback(self, *, invocation_context: InvocationContext, event: Event) -> None:
        tracing = current_tracing()
        run = tracing.recorder.current_run() if tracing is not None else None
        if run is not None and not event.partial and event.custom_metadata:
            cost = event.custom_metadata.get(wire_names.COST_USD)
            if isinstance(cost, (int, float)):
                run.costs[event.id] = float(cost)
        return None

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        if tool.name == LOAD_SKILL and current_tracing() is not None:
            name = tool_args.get("skill_name")
            if isinstance(name, str):
                trace.get_current_span().set_attribute("gen_ai.skill.name", name)
        return None
