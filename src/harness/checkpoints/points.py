"""The two points of a heavy turn where the harness consults the advisor, and what the
host sets about them."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

from .wording import PLAN_BRIEF


class Checkpoint(str, Enum):
    """``PLAN``: once the inputs are read, before the work. ``REVIEW``: before a
    deliverable is handed over, or before the answer stands."""

    PLAN = "plan"
    REVIEW = "review"


@dataclass(frozen=True)
class CheckpointSettings:
    """What the host decides.

    ``review_checklist`` is what the advisor checks a deliverable or an answer against.
    ``deliverables`` names the tools that hand something over to the person: the first
    call to one on a heavy turn is held for the review. ``plan_brief`` is what the
    advisor is asked at the plan. ``context_chars`` caps what the harness passes the
    advisor besides the conversation it already reads: the result just read, the
    deliverable's arguments or the answer."""

    review_checklist: str
    points: frozenset[Checkpoint] = frozenset({Checkpoint.PLAN, Checkpoint.REVIEW})
    deliverables: frozenset[str] = frozenset()
    plan_brief: str = PLAN_BRIEF
    context_chars: int = field(default=20_000)
