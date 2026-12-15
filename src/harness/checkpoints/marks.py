"""What a checkpoint leaves in the session, and which points a run has passed.

A plan's guidance rides on the result of the tool step that made the turn heavy, and a
held deliverable's review is that call's result: both under ``CHECKPOINT_KEY``. An
answer's review is a note (``replies/agent_note.py``) of kind ``REVIEW_NOTE_KIND``, read
back by the text it was answered with.
Reading these back from the run's events is how a resumed run knows what it has done."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from google.adk.agents.readonly_context import ReadonlyContext
from google.genai import types

from ..replies.agent_note import NOTE_CALL
from .points import Checkpoint
from .wording import ANSWER_NOTE
from .turn import run_events

CHECKPOINT_KEY = "advisor_checkpoint"
REVIEW_NOTE_KIND = "advisor_review"
HELD_STATUS = "held_for_review"
# How an answer's review note begins (``wording.ANSWER_NOTE``): only a note the harness
# wrote is answered with it, so a call the model wrote under the note's name never counts.
REVIEW_NOTE_START = ANSWER_NOTE.split("{", 1)[0]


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
    response = part.function_response
    if response is None:
        return None
    answer = response.response or {}
    if response.name == NOTE_CALL:
        note = answer.get("note")
        return Checkpoint.REVIEW if isinstance(note, str) and note.startswith(REVIEW_NOTE_START) else None
    if not is_marked(answer):
        return None
    point = answer[CHECKPOINT_KEY].get("point")
    return next((known for known in Checkpoint if known.value == point), None)
