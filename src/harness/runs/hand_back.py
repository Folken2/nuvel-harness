"""A call a background task handed back to the run that started it.

A task (./tasks.py) has nobody to ask, so a call its approval gate would put to the person
can't run there. With hand-back on (approval/gate.py), the gate answers that call with
``handed_back_answer`` and the task ends. Its frames then say which call it was
(./task_progress.py), and the parent's next model call is that same call, made by the
parent's run itself (plugins/hand_back.py), with an id that marks it, so the parent's
gate puts it to the person (``is_handed_back``).

What goes back is the call the task's model made, read from the task's own model events
by its id. A tool answer can't name a call of its own making: one that pretends to be a
hand-back only hands back the call that reached it, which then asks the person anyway.

Pure: no ADK callbacks here.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from google.genai import types

__all__ = ["HANDED_BACK_REASON", "HandedBack"]

# The status a handed-back call's answer carries in the task.
HANDED_BACK = "handed_back"
# The id of the call the parent makes in the task's place.
CALL_ID_PREFIX = "handed-back-"
# Why the parent's gate asks about it, for the card.
HANDED_BACK_REASON = "A background task wanted to make this call"

TASK_NOTE = (
    "This call needs the person's approval, and a background task can't ask, so the task"
    " stops here and the conversation that started it will put this call to the person."
    " It hasn't run."
)
PARENT_NOTE = (
    "The task stopped before a call that needs the person's approval. That call is made"
    " next in this conversation, where the person is asked about it: don't make it again"
    " yourself."
)


@dataclass(frozen=True)
class HandedBack:
    """The call, as the task's model made it."""

    task_id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


def handed_back_answer() -> dict[str, Any]:
    """What the task's model reads for the call, in the call's place."""
    return {"status": HANDED_BACK, "note": TASK_NOTE}


def is_handed_back_answer(response: object) -> bool:
    return isinstance(response, dict) and response.get("status") == HANDED_BACK


def call_id(task_id: str) -> str:
    return f"{CALL_ID_PREFIX}{task_id}"


def is_handed_back(function_call_id: str | None) -> bool:
    """Whether a call in the parent is one a task handed back. The mark only ever makes
    the gate ask: a call that wore it without being one would be asked about, not run."""
    return bool(function_call_id) and str(function_call_id).startswith(CALL_ID_PREFIX)


def raised_call(handed: HandedBack) -> types.Content:
    """The parent's model turn that makes the call."""
    call = types.FunctionCall(id=call_id(handed.task_id), name=handed.tool, args=dict(handed.args))
    return types.Content(role="model", parts=[types.Part(function_call=call)])
