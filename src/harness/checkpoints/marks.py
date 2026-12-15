"""What a checkpoint leaves in the session, and which points a run has passed.

A plan's guidance rides on the result of the tool step that made the turn heavy, and a
held deliverable's review is that call's result: both under ``CHECKPOINT_KEY``. An
answer's review is a note (``replies/agent_note.py``) of kind ``REVIEW_NOTE_KIND``.
Reading these back from the run's events is how a resumed run knows what it has done."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from google.adk.agents.readonly_context import ReadonlyContext
from google.genai import types

from ..replies.agent_note import NOTE_CALL
from .points import Checkpoint
from .turn import run_events

CHECKPOINT_KEY = "advisor_checkpoint"
REVIEW_NOTE_KIND = "advisor_review"
HELD_STATUS = "held_for_review"


def mark(point: Checkpoint, guidance: str, instruction: str) -> dict[str, str]:
    """What the agent reads at a checkpoint."""
    return {"point": point.value, "guidance": guidance, "instruction": instruction}


def is_marked(result: Any) -> bool:
    return isinstance(result, Mapping) and isinstance(result.get(CHECKPOINT_KEY), Mapping)


def points_passed(context: ReadonlyContext) -> set[Checkpoint]:
    """The points this run's events show a consultation for."""
    return {
        point
        for event in run_events(context)
        for part in (event.content.parts if event.content else None) or []
        for point in [_point_of(part)]
        if point is not None
    }


def _point_of(part: types.Part) -> Optional[Checkpoint]:
    """The checkpoint a part of an event records, if any."""
    call = part.function_call
    if call is not None:
        noted = call.name == NOTE_CALL and (call.args or {}).get("kind") == REVIEW_NOTE_KIND
        return Checkpoint.REVIEW if noted else None
    response = part.function_response
    if response is None or not is_marked(response.response):
        return None
    point = (response.response or {})[CHECKPOINT_KEY].get("point")
    return next((known for known in Checkpoint if known.value == point), None)
