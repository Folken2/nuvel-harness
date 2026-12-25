"""What a model call's prompt is made of: how much is instruction, tools and conversation.

A provider reports one figure for the whole prompt. This measures each part of the request
beside it, so a product can say what fills a conversation: the instruction, the tools
declared, the summary of older turns, the messages and the tool calls with their results.

The sizes are characters, not tokens: every provider counts tokens its own way, and only
the total it reports is exact. A reader shares that total out by these sizes. Pictures and
files say nothing in characters, so they are counted, and what one weighs is the reader's
to decide. Sizes only: no text of the prompt is kept.

Pure. ``plugins/prompt_parts.py`` measures each request and leaves the sizes for the ledger.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from typing import Any

from google.adk.events.event import Event
from google.adk.models import LlmRequest
from google.genai import types

from .. import result_text
from ..once_per_object import OncePerObject, shallow

VERSION = 1


@dataclass(frozen=True)
class PromptParts:
    """One request, by part. Characters, except ``images`` and ``files``, which are counts."""

    instruction: int = 0
    tools: int = 0
    # Older turns, rolled up into a summary.
    summary: int = 0
    # What the person and the model wrote, thinking included.
    messages: int = 0
    # The model's calls and what the tools gave back.
    tool_use: int = 0
    images: int = 0
    files: int = 0

    def as_details(self) -> dict[str, int]:
        """The sizes as a ledger row's details hold them."""
        return {"version": VERSION, **asdict(self)}


def _call_shape(call: types.FunctionCall) -> tuple[Any, ...]:
    return (call.name, *shallow(call.args))


_call_chars: OncePerObject[types.FunctionCall, int] = OncePerObject(
    lambda call: len(call.name or "") + len(result_text.text_of(call.args or {})), _call_shape
)


def _instruction_chars(instruction: Any) -> int:
    if not instruction:
        return 0
    if isinstance(instruction, str):
        return len(instruction)
    if isinstance(instruction, types.Content):
        return sum(len(part.text or "") for part in instruction.parts or [])
    if isinstance(instruction, types.Part):
        return len(instruction.text or "")
    if isinstance(instruction, (list, tuple)):
        return sum(_instruction_chars(item) for item in instruction)
    return len(str(instruction))


def _declaration_chars(declaration: types.FunctionDeclaration) -> int:
    chars = len(declaration.name or "") + len(declaration.description or "")
    if declaration.parameters_json_schema is not None:
        chars += len(json.dumps(declaration.parameters_json_schema, default=str, ensure_ascii=False))
    elif declaration.parameters is not None:
        chars += len(declaration.parameters.model_dump_json(exclude_none=True))
    return chars


def _tools_chars(tools: Iterable[Any]) -> int:
    return sum(
        _declaration_chars(declaration)
        for tool in tools
        if isinstance(tool, types.Tool)
        for declaration in tool.function_declarations or ()
    )


def summary_texts(events: Iterable[Event]) -> frozenset[str]:
    """The texts of the summaries a session holds: in a request, a summary is an ordinary
    message, and only the session's events say which one it is."""
    return frozenset(
        part.text
        for event in events
        if event.actions and event.actions.compaction and event.actions.compaction.compacted_content
        for part in event.actions.compaction.compacted_content.parts or []
        if part.text
    )


def measure(request: LlmRequest, summaries: Collection[str] = frozenset()) -> PromptParts:
    """The request's parts. ``summaries`` are the texts that are a summary (``summary_texts``)."""
    summary = messages = tool_use = images = files = 0
    for content in request.contents:
        for part in content.parts or []:
            if part.function_response is not None:
                tool_use += result_text.read(part.function_response).chars
            elif part.function_call is not None:
                tool_use += _call_chars(part.function_call)
            elif part.text is not None:
                if part.text in summaries:
                    summary += len(part.text)
                else:
                    messages += len(part.text)
            elif (data := part.inline_data or part.file_data) is not None:
                if (data.mime_type or "").startswith("image/"):
                    images += 1
                else:
                    files += 1
    config = request.config
    return PromptParts(
        instruction=_instruction_chars(config.system_instruction) if config else 0,
        tools=_tools_chars(config.tools or ()) if config else 0,
        summary=summary,
        messages=messages,
        tool_use=tool_use,
        images=images,
        files=files,
    )
