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

This works on the messages LiteLLM sends (the OpenAI chat format) and on LiteLLM's
``cache_control_injection_points``, never on the session.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

__all__ = ["steady_cache_points"]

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
