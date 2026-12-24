"""The run meter: one line telling the model what its run has used of its limits. Pure.

``RunLimits`` pauses a run at its step, cost or time limit, but the model can't see them
coming, so it can't plan to finish inside them. The meter shows it, as one short line at
the end of the request:
"Run meter (from the system, not the person): steps 12 of 60, ...".

The line changes at every call, so where it goes is what keeps the prompt cache whole:

- **Request only, at the very end.** It is never written to the session, and the next
  call doesn't send it again, so no message a provider cached ever changes.
- **Only after tool results.** The request must end in tool results, or in user messages
  that follow them (a reminder, a steered message, a picture a tool attached for one
  step). The model client then puts its moving cache point on the last tool result
  (``context/cache_points.py``), and ADK's Gemini cache keeps the last batch of user
  messages out of what it caches, so the meter is always past what is cached: it is
  read at full price on this call, and nothing cached is lost on the next one. A
  request that ends in the person's message, where the point would sit on the meter
  itself, gets no meter. That is the start of a turn, when the run has used nothing yet.

The plugin is ``plugins/run_meter.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

from google.genai import types

from .ceiling import Ceiling, RunBudget

__all__ = ["MeterSettings", "meter_line", "with_meter"]

STEPS = "steps"
COST = "cost"
TIME = "time"
KINDS = frozenset({STEPS, COST, TIME})

LEAD = "Run meter (from the system, not the person): "
CLOSE = "Plan your work to finish within these limits."


@dataclass(frozen=True)
class MeterSettings:
    """What the meter shows and when.

    ``show``: which limits it names, of ``"steps"``, ``"cost"`` and ``"time"``. Leave
    cost out when your ``RunCosts`` prices nothing, or the model reads $0.00 forever.
    ``from_share``: the meter appears once any limit it shows is at least this share
    used. Half by default: shown from the first step (0), a small model takes a limit it is
    nowhere near for a reason to stop, and hands in a list it read one page of. ``in_tasks``: whether a background task's
    run gets it too.
    """

    show: frozenset[str] = field(default_factory=lambda: KINDS)
    from_share: float = 0.5
    in_tasks: bool = True

    def __post_init__(self) -> None:
        unknown = set(self.show) - KINDS
        if unknown:
            raise ValueError(f"show takes only steps, cost and time, not {sorted(unknown)}")
        if not 0.0 <= self.from_share < 1.0:
            raise ValueError("from_share must be at least 0 and below 1")


def _seconds(value: float) -> str:
    whole = int(value)
    hours, rest = divmod(whole, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {seconds:02d}s"
    return f"{seconds}s"


def _limited(value: float) -> bool:
    return math.isfinite(value) and value > 0


def meter_line(budget: RunBudget, ceiling: Ceiling, now: float, settings: MeterSettings) -> Optional[str]:
    """The meter's text for a run that has used ``budget`` of ``ceiling`` at ``now``;
    None when it shows no limit, or none has reached ``from_share``."""
    elapsed = max(0.0, now - budget.started_at)
    items: list[str] = []
    shares: list[float] = []
    if STEPS in settings.show and _limited(ceiling.steps):
        items.append(f"steps {budget.steps} of {ceiling.steps} (each model call and tool call is one)")
        shares.append(budget.steps / ceiling.steps)
    if TIME in settings.show and _limited(ceiling.seconds):
        items.append(f"time {_seconds(elapsed)} of {_seconds(ceiling.seconds)}")
        shares.append(elapsed / ceiling.seconds)
    if COST in settings.show and _limited(ceiling.cost_usd):
        items.append(f"cost ${budget.cost_usd:.2f} of ${ceiling.cost_usd:.2f}")
        shares.append(budget.cost_usd / ceiling.cost_usd)
    if not items or max(shares) < settings.from_share:
        return None
    return f"{LEAD}{'; '.join(items)}. {CLOSE}"


def _results(content: types.Content) -> bool:
    return content.role == "user" and any(part.function_response is not None for part in content.parts or ())


def _after_tool_results(contents: Sequence[types.Content]) -> bool:
    """Whether the request ends in tool results, or in user messages after them."""
    for content in reversed(contents):
        if _results(content):
            return True
        if content.role != "user":
            return False
    return False


def with_meter(contents: Sequence[types.Content], line: str) -> list[types.Content]:
    """The request's messages with the meter last, when they end after tool results;
    otherwise as they are. ``contents`` is not changed."""
    out = list(contents)
    if _after_tool_results(out):
        out.append(types.Content(role="user", parts=[types.Part(text=line)]))
    return out
