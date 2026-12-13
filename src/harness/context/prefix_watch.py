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
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

from google.adk.models import LlmRequest
from google.genai import types

from .. import result_text
from ..once_per_object import OncePerObject, shallow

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
    shapes: tuple[str, ...] = ()


@dataclass(frozen=True)
class Comparison:
    change: str
    # How many leading messages are the same as the previous call's, and how many it had.
    kept: int
    before: int
    # How many messages this call sends.
    now: int
    was: str = ""
    became: str = ""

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


# Fields present on the common message/part/tool shapes handled without pydantic dumps.
_MESSAGE_FIELDS = frozenset({"role", "parts"})
_PART_RESULT_FIELDS = frozenset({"function_response"})
_PART_CALL_FIELDS = frozenset({"function_call"})
_PART_TEXT_FIELDS = frozenset({"text", "thought"})
_RESULT_FIELDS = frozenset({"id", "name", "response"})
_CALL_FIELDS = frozenset({"id", "name", "args"})
_TOOL_FIELDS = frozenset({"function_declarations"})
_DECL_FIELDS = frozenset({"name", "description", "parameters_json_schema"})


def _only(model: Any, fields: frozenset[str]) -> bool:
    """Whether nothing but ``fields`` says anything: any other field set is set to nothing."""
    fields_set = model.model_fields_set
    if fields_set <= fields:
        return True
    return all(getattr(model, name, None) in (None, [], ()) for name in fields_set - fields)


def _call_shape(call: types.FunctionCall) -> tuple[Any, ...]:
    args = call.args
    if isinstance(args, dict):
        return (call.id, call.name, id(args), *map(id, args.values()))
    return (call.id, call.name, id(args))


_call_digest: OncePerObject[types.FunctionCall, str] = OncePerObject(
    lambda call: _digest([call.id or "", call.name or "", call.args or {}]),
    _call_shape,
)


@lru_cache(maxsize=512)
def _str_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]

# Cached schema JSON digests by dict identity + shallow shape, so shared immutable tool
# schemas (e.g. MCP tools across every step of a run) aren't serialized at every call.
_SCHEMA_CACHE_MAX = 256
_schema_digests: OrderedDict[int, tuple[dict[str, Any], tuple[int, ...], bytes]] = OrderedDict()


def _schema_digest(schema: Any) -> bytes:
    if isinstance(schema, dict):
        key = id(schema)
        shape = shallow(schema)
        cached = _schema_digests.get(key)
        if cached is not None and cached[0] is schema and cached[1] == shape:
            _schema_digests.move_to_end(key)
            return cached[2]
        encoded = hashlib.sha256(
            json.dumps(schema, default=str, ensure_ascii=False).encode()
        ).digest()
        _schema_digests[key] = (schema, shape, encoded)
        _schema_digests.move_to_end(key)
        while len(_schema_digests) > _SCHEMA_CACHE_MAX:
            _schema_digests.popitem(last=False)
        return encoded
    return json.dumps(schema, default=str, ensure_ascii=False).encode()


def _fast_message_digest(content: types.Content) -> Optional[str]:
    """Digests messages made of text, thoughts, function calls and function responses
    directly without pydantic JSON serialization; None falls back to ``_json_digest``."""
    parts = content.parts
    if not parts or not (content.model_fields_set <= _MESSAGE_FIELDS or _only(content, _MESSAGE_FIELDS)):
        return None
    role = content.role or ""
    if len(parts) == 1:
        part = parts[0]
        response = part.function_response
        if response is not None:
            if (part.model_fields_set <= _PART_RESULT_FIELDS or _only(part, _PART_RESULT_FIELDS)) and (
                response.model_fields_set <= _RESULT_FIELDS or _only(response, _RESULT_FIELDS)
            ):
                return f"R:{role}:{result_text.read(response).call_digest[:12]}"
            return None
        call = part.function_call
        if call is not None:
            if (part.model_fields_set <= _PART_CALL_FIELDS or _only(part, _PART_CALL_FIELDS)) and (
                call.model_fields_set <= _CALL_FIELDS or _only(call, _CALL_FIELDS)
            ):
                return f"C:{role}:{_call_digest(call)}"
            return None
        text = part.text
        if text is not None and (part.model_fields_set <= _PART_TEXT_FIELDS or _only(part, _PART_TEXT_FIELDS)):
            tag = "T" if part.thought else "P"
            return f"{tag}:{role}:{text if len(text) <= 64 else _str_digest(text)}"
        return None
    tokens: list[str] = [role]
    for part in parts:
        response = part.function_response
        if response is not None:
            if not (part.model_fields_set <= _PART_RESULT_FIELDS or _only(part, _PART_RESULT_FIELDS)) or not (
                response.model_fields_set <= _RESULT_FIELDS or _only(response, _RESULT_FIELDS)
            ):
                return None
            tokens.append("R:" + result_text.read(response).call_digest[:12])
            continue
        call = part.function_call
        if call is not None:
            if not (part.model_fields_set <= _PART_CALL_FIELDS or _only(part, _PART_CALL_FIELDS)) or not (
                call.model_fields_set <= _CALL_FIELDS or _only(call, _CALL_FIELDS)
            ):
                return None
            tokens.append("C:" + _call_digest(call))
            continue
        text = part.text
        if text is not None:
            if not (part.model_fields_set <= _PART_TEXT_FIELDS or _only(part, _PART_TEXT_FIELDS)):
                return None
            tag = "T:" if part.thought else "P:"
            tokens.append(f"{tag}{len(text)}:{text if len(text) <= 64 else _str_digest(text)}")
            continue
        return None
    return "\x00".join(tokens)


def _message_digest(content: types.Content) -> str:
    return _fast_message_digest(content) or _json_digest(content)


def _instruction_digest(instruction: Any) -> str:
    if not instruction:
        return "empty"
    if isinstance(instruction, str):
        return _str_digest(instruction)
    return _digest(_dumped(instruction))


def _tools_digest(tools: Any) -> str:
    if not tools:
        return "empty"
    digest = hashlib.sha256()
    for tool in tools:
        if isinstance(tool, types.Tool) and (tool.model_fields_set <= _TOOL_FIELDS or _only(tool, _TOOL_FIELDS)):
            decls = tool.function_declarations or ()
            fast = True
            chunk = hashlib.sha256(b"decls")
            for decl in decls:
                if not (decl.model_fields_set <= _DECL_FIELDS or _only(decl, _DECL_FIELDS)):
                    fast = False
                    break
                chunk.update(b"\x00" + (decl.name or "").encode() + b"\x01" + (decl.description or "").encode() + b"\x02")
                chunk.update(_schema_digest(decl.parameters_json_schema))
            if fast:
                digest.update(chunk.digest() + b"\x00")
                continue
        digest.update(_json(tool).encode() + b"\x00")
    return digest.hexdigest()[:12]


def _part_kind(part: types.Part) -> str:
    if part.function_call is not None:
        return "call"
    if part.function_response is not None:
        return "result"
    if part.text is not None:
        return "thought" if part.thought else "text"
    if part.inline_data is not None:
        mime = part.inline_data.mime_type or ""
        return "image" if mime.startswith("image/") else "file"
    if part.file_data is not None:
        return "file"
    return "other"


def _shape(content: types.Content) -> str:
    kinds = list(dict.fromkeys(_part_kind(part) for part in content.parts or []))
    return f"{content.role or '?'}:{'+'.join(kinds) or 'empty'}"


def fingerprint(request: LlmRequest) -> Fingerprint:
    config = request.config
    return Fingerprint(
        instruction=_instruction_digest(config.system_instruction if config else None),
        tools=_tools_digest(config.tools if config else None),
        messages=tuple(_message_digest(content) for content in request.contents),
        shapes=tuple(_shape(content) for content in request.contents),
    )


def _shape_at(fingerprint: Fingerprint, index: int) -> str:
    return fingerprint.shapes[index] if index < len(fingerprint.shapes) else "-"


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
    if kept == before:
        return Comparison(SAME, kept, before, now)
    return Comparison(HISTORY, kept, before, now, _shape_at(previous, kept), _shape_at(current, kept))
