"""Keeps a model call on one half of an event that /run_sse sends in two.

ADK's /run_sse sends an event that has both content and an ``artifact_delta`` as two
frames with the same id: the content with the delta cleared, then a copy without content
that carries the delta. Both kept the model call's usage and metadata, so a reader adding
up a run's frames counted that call twice, with its cost and whatever else a product puts
in the metadata. A step saves files before its model call when older results are masked
(``plugins/old_results.py``), so every call that masked arrived twice.

The second half keeps what says which event it is and what it did (its id, author,
invocation and actions) and loses the fields that describe the model call.
"""

from __future__ import annotations

import json
from typing import Any

DATA = "data: "
# LlmResponse's fields that belong to one model call, as /run_sse spells them.
MODEL_CALL_FIELDS = frozenset({
    "usageMetadata",
    "customMetadata",
    "cacheCreationTokenCount",
    "modelVersion",
    "finishReason",
    "avgLogprobs",
    "logprobsResult",
    "cacheMetadata",
    "citationMetadata",
    "groundingMetadata",
    "interactionId",
})


class SplitEvents:
    """One per run: reads its frames in order and trims each second half."""

    def __init__(self) -> None:
        self._last_id: str | None = None

    def frame(self, frame: str) -> str:
        """The frame as readers should get it: unchanged unless it is a second half."""
        event = _event(frame)
        if event is None or not isinstance(event.get("id"), str):
            return frame
        previous, self._last_id = self._last_id, event["id"]
        if not _is_second_half(event, previous):
            return frame
        kept = {key: value for key, value in event.items() if key not in MODEL_CALL_FIELDS}
        return DATA + json.dumps(kept, ensure_ascii=False, separators=(",", ":"))


def _event(frame: str) -> dict[str, Any] | None:
    if not frame.startswith(DATA) or "\n" in frame:
        return None
    try:
        event = json.loads(frame[len(DATA):])
    except ValueError:
        return None
    return event if isinstance(event, dict) else None


def _is_second_half(event: dict[str, Any], previous_id: str | None) -> bool:
    actions = event.get("actions")
    return (
        event["id"] == previous_id
        and "content" not in event
        and isinstance(actions, dict)
        and bool(actions.get("artifactDelta"))
        and not MODEL_CALL_FIELDS.isdisjoint(event)
    )
