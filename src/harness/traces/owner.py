"""Whose run a trace is."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Optional

from google.adk.agents.invocation_context import InvocationContext

from ..runs.registry import TASK_SESSION_MARK


@dataclass(frozen=True)
class TraceOwner:
    app_name: str
    user_id: str
    conversation_id: str
    run_id: str
    # What else the run's own span says, by attribute name.
    attributes: Mapping[str, str] = field(default_factory=dict)


def owner_of_session(context: InvocationContext) -> Optional[TraceOwner]:
    """As ADK names them: the session is the conversation, and the invocation the run. A
    background task's run is its conversation's."""
    session = context.session
    return TraceOwner(
        app_name=session.app_name,
        user_id=session.user_id,
        conversation_id=session.id.split(TASK_SESSION_MARK, 1)[0],
        run_id=context.invocation_id,
    )
