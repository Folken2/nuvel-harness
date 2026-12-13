"""Where a request's moving cache point goes, so the next request can read it back. Pure.

A model that caches a marked prefix is asked, at each call, to cache up to the last
message (``prompt_cache.py``); the next call reads that prefix back while it starts the
same way. Some requests end in messages the next one won't carry: a file or a picture a
tool attached for one step only. A point on them caches a prefix no later request
starts with, so the write is paid for and never read, and the call after it starts again
from the point before.

So when a request ends in user messages that follow tool results, the point goes on the
last tool result instead. Whatever comes after it, sent once or kept, is read in full on
this call, and the next call reads everything up to the point back. Requests that end
any other way keep their point where it was.

A provider looks back only so far from a point for a prefix it cached (Anthropic: twenty
blocks), and one step of many parallel calls adds more than that. So a third point goes
where the step before this one ended, the message before the last assistant message:
the point the previous request wrote at, which this one reads back however wide the
newest step is (``with_lookback_point``). It is added only while there is room, at most
four points in all.

This works on the messages LiteLLM sends (the OpenAI chat format) and on LiteLLM's
``cache_control_injection_points``, never on the session.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

__all__ = ["steady_cache_points", "with_lookback_point"]

MAX_POINTS = 4

_RESULT_ROLES = frozenset({"tool", "tool_responses"})


def _role(message: Any) -> Optional[str]:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def _last_kept(messages: Sequence[Any]) -> Optional[int]:
    """The index of the last tool result when the request ends in user messages after
    it; None when the last message is where the point belongs."""
    index = len(messages) - 1
    while index >= 0 and _role(messages[index]) == "user":
        index -= 1
    if index == len(messages) - 1 or index < 0:
        return None
    return index if _role(messages[index]) in _RESULT_ROLES else None


def _is_last_message(point: Any, count: int) -> bool:
    if not isinstance(point, dict) or point.get("location") != "message" or point.get("role") is not None:
        return False
    index = point.get("index")
    return isinstance(index, int) and not isinstance(index, bool) and index in (-1, count - 1)


def steady_cache_points(messages: Sequence[Any], points: Any) -> Any:
    """``points`` with the one on the last message moved to the last tool result, when
    the request ends in user messages after tool results; otherwise ``points`` as given."""
    if not isinstance(points, list) or not messages:
        return points
    kept = _last_kept(messages)
    if kept is None:
        return points
    return [{**point, "index": kept} if _is_last_message(point, len(messages)) else point for point in points]


def _previous_end(messages: Sequence[Any]) -> Optional[int]:
    for index in range(len(messages) - 1, 0, -1):
        if _role(messages[index]) == "assistant":
            before = index - 1
            return before if _role(messages[before]) in {"user", *_RESULT_ROLES} else None
    return None


def with_lookback_point(messages: Sequence[Any], points: Any) -> Any:
    """``points`` with one more on the message where the step before the newest one
    ended; ``points`` as given when there is no such step, no room, or a point there."""
    if not isinstance(points, list) or len(points) >= MAX_POINTS:
        return points
    end = _previous_end(messages)
    last = next((point for point in points if _is_last_message(point, len(messages)) or _is_message_index(point)), None)
    if end is None or last is None or any(_is_message_index(point) and point["index"] == end for point in points):
        return points
    return [*points, {"location": "message", "index": end, "control": last.get("control", {"type": "ephemeral"})}]


def _is_message_index(point: Any) -> bool:
    return (
        isinstance(point, dict)
        and point.get("location") == "message"
        and point.get("role") is None
        and isinstance(point.get("index"), int)
        and not isinstance(point.get("index"), bool)
    )
