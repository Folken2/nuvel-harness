"""One consultation at a checkpoint, made by the harness rather than the agent.

It goes through the same tool the agent would call (``tools/consult.py``), so the
per-turn and per-conversation budgets, the route, the metering and the timeout are the
same. It is made under a call id the run fixes (``<run id>:<point>``): a run that a
restart resumes keeps its id, so a consultation made again after a restart cut the first
one off is metered under the same id, and the meter writes the same row.

No call is made when the turn has no advisor or its budget is spent; the route's own
check covers an advisor that can't be reached. Either way, and when the advisor fails,
there is no guidance and the turn carries on as it would have without the checkpoint."""

from __future__ import annotations

import json
from typing import Any, Optional

from google.adk.tools.tool_context import ToolContext

from ..tools.consult import AdvisorConsultTool, AdvisorToolset
from .points import Checkpoint


def call_id(run_id: str, point: Checkpoint) -> str:
    return f"{run_id}:{point.value}"


def within(text: str, limit: int) -> str:
    """``text`` held to ``limit`` characters: its start and its end, which on a file cut
    off at the end is where the trouble shows."""
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = len(text) - (limit - head)
    return f"{text[:head]}\n[... {tail - head} characters left out ...]\n{text[tail:]}"


def as_text(value: Any) -> str:
    """A tool's result or arguments as the advisor reads them."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


async def consult(
    advisor: AdvisorToolset,
    context: ToolContext,
    point: Checkpoint,
    question: str,
    material: str,
) -> Optional[tuple[AdvisorConsultTool, dict[str, Any]]]:
    """The tool consulted at ``point`` and its result, or None when no call was made."""
    tools = await advisor.get_tools(context)
    tool = next((tool for tool in tools if isinstance(tool, AdvisorConsultTool)), None)
    if tool is None or not tool.has_remaining_budget(context):
        return None
    own_id = context.function_call_id
    context.function_call_id = call_id(context.invocation_id, point)
    try:
        args = {"question": question, "context": material}
        return tool, await tool.run_async(args=args, tool_context=context)
    finally:
        context.function_call_id = own_id


def guidance_of(result: dict[str, Any]) -> Optional[str]:
    """An answered consultation's guidance; None for a failed or refused one."""
    guidance = result.get("guidance") if result.get("status") == "ok" else None
    return guidance if isinstance(guidance, str) and guidance.strip() else None
