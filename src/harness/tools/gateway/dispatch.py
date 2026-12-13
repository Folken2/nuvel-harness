"""Calls to loaded tools through one declared tool, so loading never changes the tools list.

A provider caches a request's prefix in the order tools, system, messages: a tool added
to the list starts the cache over for the whole conversation. So the list holds only the
gateway's two tools, ``find_tools`` and ``call_tool``, and a loaded tool's parameters
reach the model in ``find_tools``'s result, a message that is cached like any other.

The model calls a loaded tool as ``call_tool(name, arguments)``. Its answer is turned
into a call of the real tool before anything acts on it (``from_dispatch``), so the
approval gate, the events and everything downstream see the tool by its own name. Each
request turns those calls and their results back into ``call_tool`` ones
(``to_dispatch``), the same way every time, so the model reads the calls as it made
them and the messages a provider cached never change. Pure; nothing passed in is changed.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Sequence
from typing import Any, Optional

from google.genai import types

CALL_TOOL = "call_tool"


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _dispatched_part(part: types.Part, names: Collection[str]) -> Optional[types.Part]:
    call, response = part.function_call, part.function_response
    if call is not None and call.name in names:
        wrapped = types.FunctionCall(id=call.id, name=CALL_TOOL, args={"name": call.name, "arguments": dict(call.args or {})})
        return part.model_copy(update={"function_call": wrapped})
    if response is not None and response.name in names:
        return part.model_copy(update={"function_response": response.model_copy(update={"name": CALL_TOOL})})
    return None


def to_dispatch(contents: Sequence[types.Content], names: Collection[str]) -> list[types.Content]:
    """The request's messages with every call of one of ``names``, and its result, as a
    ``call_tool`` one."""
    out: list[types.Content] = []
    for content in contents:
        parts = content.parts or []
        changed = [_dispatched_part(part, names) for part in parts]
        if not any(changed):
            out.append(content)
            continue
        out.append(content.model_copy(update={"parts": [new or old for new, old in zip(changed, parts)]}))
    return out


def from_dispatch(content: Optional[types.Content], names: Collection[str]) -> Optional[types.Content]:
    """The model's answer with each ``call_tool`` of one of ``names`` as a call of that
    tool; None when it has none."""
    if content is None or not content.parts:
        return None
    changed = [_real_part(part, names) for part in content.parts]
    if not any(changed):
        return None
    return content.model_copy(update={"parts": [new or old for new, old in zip(changed, content.parts)]})


def _real_part(part: types.Part, names: Collection[str]) -> Optional[types.Part]:
    call = part.function_call
    if call is None or call.name != CALL_TOOL:
        return None
    args = call.args or {}
    name = args.get("name")
    if not isinstance(name, str) or name not in names:
        return None
    real = types.FunctionCall(id=call.id, name=name, args=_arguments(args.get("arguments")))
    return part.model_copy(update={"function_call": real})
