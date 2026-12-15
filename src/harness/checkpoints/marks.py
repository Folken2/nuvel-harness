"""What a checkpoint leaves behind: what the agent reads, and the run's record.

The agent reads a plan's guidance on the result of the tool step that made the turn
heavy, and a held deliverable's review as that call's result, both under
``CHECKPOINT_KEY``; an answer's review comes as a note (``replies/agent_note.py``) of kind
``REVIEW_NOTE_KIND``.

The run's record is a session state key, written with the event of the step that
consulted: which points the run has passed and what they cost. It is read back on a
resume, where the events alone don't say it (a cut result keeps the guidance only as
text) and the run's ceiling rebuilds its cost from events that don't carry it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.tool_context import ToolContext

from .points import Checkpoint

CHECKPOINT_KEY = "advisor_checkpoint"
REVIEW_NOTE_KIND = "advisor_review"
HELD_STATUS = "held_for_review"
# Session state, saved with the step's event: {"run", "passed", "cost_usd"}.
RECORD_KEY = "advisor_checkpoints"


def mark(point: Checkpoint, guidance: str, instruction: str) -> dict[str, str]:
    """What the agent reads at a checkpoint."""
    return {"point": point.value, "guidance": guidance, "instruction": instruction}


def is_marked(result: Any) -> bool:
    return isinstance(result, Mapping) and isinstance(result.get(CHECKPOINT_KEY), Mapping)


def _record(context: ReadonlyContext) -> Mapping[str, Any]:
    record = context.state.get(RECORD_KEY)
    if isinstance(record, Mapping) and record.get("run") == context.invocation_id:
        return record
    return {}


def points_passed(context: ReadonlyContext) -> set[Checkpoint]:
    """The points this run has consulted the advisor at."""
    passed = _record(context).get("passed") or []
    return {point for point in Checkpoint if point.value in passed}


def cost_recorded(context: ReadonlyContext) -> float:
    """What this run's checkpoints have cost so far, as the run's ceiling counts it."""
    cost = _record(context).get("cost_usd")
    return float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0


def record(context: ToolContext, point: Checkpoint, cost_usd: float) -> None:
    """Adds ``point`` and its cost to the run's record, in the state of the step's event."""
    passed = sorted({*(p.value for p in points_passed(context)), point.value})
    context.state[RECORD_KEY] = {
        "run": context.invocation_id,
        "passed": passed,
        "cost_usd": cost_recorded(context) + cost_usd,
    }
