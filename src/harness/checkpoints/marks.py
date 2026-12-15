"""What a checkpoint leaves behind: what the agent reads, and the run's record.

The agent reads a plan's guidance on the result of the tool step that made the turn
heavy, and a held deliverable's review as that call's result, both under
``CHECKPOINT_KEY``; an answer's review comes as a note (``replies/agent_note.py``) of kind
``REVIEW_NOTE_KIND``.

The run's record is one session state key per point, written with the event of the step
that consulted: the run that passed it and what it cost. Each key is written once and
never read back to be added to, so the record holds however a step's parallel calls
share their state. It is read back on a resume, where the events alone don't say it (a
cut result keeps the guidance only as text) and the run's ceiling rebuilds its cost from
events that don't carry it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.tool_context import ToolContext

from .points import Checkpoint

CHECKPOINT_KEY = "advisor_checkpoint"
REVIEW_NOTE_KIND = "advisor_review"
HELD_STATUS = "held_for_review"
# Session state per point, saved with the step's event: {"run", "cost_usd"}.
RECORD_PREFIX = "advisor_checkpoints:"


def mark(point: Checkpoint, guidance: str, instruction: str) -> dict[str, str]:
    """What the agent reads at a checkpoint."""
    return {"point": point.value, "guidance": guidance, "instruction": instruction}


def is_marked(result: Any) -> bool:
    return isinstance(result, Mapping) and isinstance(result.get(CHECKPOINT_KEY), Mapping)


def record_key(point: Checkpoint) -> str:
    return f"{RECORD_PREFIX}{point.value}"


def _record(context: ReadonlyContext, point: Checkpoint) -> Mapping[str, Any]:
    record = context.state.get(record_key(point))
    if isinstance(record, Mapping) and record.get("run") == context.invocation_id:
        return record
    return {}


def _cost(record: Mapping[str, Any]) -> float:
    cost = record.get("cost_usd")
    return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0


def points_passed(context: ReadonlyContext) -> set[Checkpoint]:
    """The points this run has consulted the advisor at."""
    return {point for point in Checkpoint if _record(context, point)}


def cost_recorded(context: ReadonlyContext) -> float:
    """What this run's checkpoints have cost so far, as the run's ceiling counts it."""
    return sum(_cost(_record(context, point)) for point in Checkpoint)


def record(context: ToolContext, point: Checkpoint, cost_usd: float) -> None:
    """Records ``point`` and its cost for this run, in the state of the step's event."""
    context.state[record_key(point)] = {"run": context.invocation_id, "cost_usd": cost_usd}
