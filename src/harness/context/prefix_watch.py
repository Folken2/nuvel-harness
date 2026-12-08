"""Whether a model call's prompt starts the way the last one did.

A provider's prompt cache holds a prefix: the instruction, the tools, then the
conversation in order. A call reads it from the cache only while that start is the same,
byte for byte, as an earlier call's. Anything that changes it (a date in the
instruction, a tool that comes and goes, an old message rewritten) makes the call pay
full price for everything after the change, and nothing says so.

This compares a request with the one before it in the same session and says where the
first difference is. It measures; it changes nothing. Pure: the plugin
(``plugins/prefix_watch.py``) remembers the last request of each session and logs.

A message's digest is only ever compared with one this module made earlier in the same
process. So a message that is nothing but tool results, which is most of a long prompt,
is digested from what each result already reads as (``result_text.py``), and no result is
read again at every call.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Optional

from google.adk.models import LlmRequest
from google.genai import types

from .. import result_text

# Where the prefix first differs from the previous call's.
SAME = "none"  # everything sent before is sent again unchanged; only new messages follow
INSTRUCTION = "instruction"
TOOLS = "tools"
HISTORY = "history"  # an earlier message changed or went: the cache holds up to it
FIRST = "first"  # the session's first call here: nothing to compare with


@dataclass(frozen=True)
class Fingerprint:
    instruction: str
    tools: str
    # One digest per message of the conversation, in order.
    messages: tuple[str, ...]


@dataclass(frozen=True)
class Comparison:
    change: str
    # How many leading messages are the same as the previous call's, and how many it had.
    kept: int
    before: int
    # How many messages this call sends.
    now: int

    @property
    def broken(self) -> bool:
        """Whether part of what was cached can't be read back."""
        return self.change in (INSTRUCTION, TOOLS, HISTORY)


def _digest(value: Any) -> str:
    text = json.dumps(value, default=str, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _dumped(value: Any) -> Any:
    return value.model_dump(mode="json", exclude_none=True) if hasattr(value, "model_dump") else value


def _json(value: Any) -> str:
    """A request's object as JSON, written by pydantic in one go; anything else as
    ``json`` writes it."""
    if hasattr(value, "model_dump_json"):
        return str(value.model_dump_json(exclude_none=True))
    return json.dumps(value, default=str, ensure_ascii=False, sort_keys=True)


def _json_digest(*values: Any) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(_json(value).encode() + b"\x00")
    return digest.hexdigest()[:12]


# The fields a message, a part and a result have set when they are nothing but results.
_MESSAGE_FIELDS = frozenset({"role", "parts"})
_PART_FIELDS = frozenset({"function_response"})
_RESULT_FIELDS = frozenset({"id", "name", "response"})


def _only(model: Any, fields: frozenset[str]) -> bool:
    """Whether nothing but ``fields`` says anything: any other field set is set to nothing."""
    extra = model.model_fields_set - fields
    return not extra or all(getattr(model, name, None) in (None, [], ()) for name in extra)


def _results_digest(content: types.Content) -> Optional[str]:
    """The digest of a message that is only tool results, each with nothing but its call's
    id, its tool's name and what came back; None for any other message, which is read whole."""
    parts = content.parts
    if not parts or not _only(content, _MESSAGE_FIELDS):
        return None
    digest = hashlib.sha256(f"results\x00{content.role or ''}".encode())
    for part in parts:
        response = part.function_response
        if response is None or not _only(part, _PART_FIELDS) or not _only(response, _RESULT_FIELDS):
            return None
        digest.update(b"\x00" + result_text.read(response).call_digest.encode())
    return digest.hexdigest()[:12]


def _message_digest(content: types.Content) -> str:
    return _results_digest(content) or _json_digest(content)


def fingerprint(request: LlmRequest) -> Fingerprint:
    config = request.config
    instruction = _dumped(config.system_instruction) if config and config.system_instruction else ""
    return Fingerprint(
        instruction=_digest(instruction),
        tools=_json_digest(*(config.tools if config and config.tools else [])),
        messages=tuple(_message_digest(content) for content in request.contents),
    )


def compare(previous: Optional[Fingerprint], current: Fingerprint) -> Comparison:
    """Where ``current`` first differs from ``previous``, in the order a provider reads a
    prompt: the tools and the instruction, then the conversation."""
    now = len(current.messages)
    if previous is None:
        return Comparison(FIRST, 0, 0, now)
    before = len(previous.messages)
    kept = 0
    for old, new in zip(previous.messages, current.messages):
        if old != new:
            break
        kept += 1
    if previous.tools != current.tools:
        return Comparison(TOOLS, 0, before, now)
    if previous.instruction != current.instruction:
        return Comparison(INSTRUCTION, 0, before, now)
    return Comparison(SAME if kept == before else HISTORY, kept, before, now)
