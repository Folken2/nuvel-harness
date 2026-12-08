"""Tool results as the model is sent them, without what only a program needs. Pure.

ADK hands a model's API each tool result as JSON: the whole result object, with a space
after every comma and colon. For a connected app (MCP) that object is an envelope: the
text the tool wrote sits in a list, in an object, as one JSON string, so each of its
quotes and line breaks is escaped; and the same data often comes a second time as
``structuredContent``, which a program reads and a model doesn't need twice. All of it is
sent again with every later model call of the conversation.

This rewrites the tool messages of one request (the OpenAI chat format LiteLLM sends),
never the session, which keeps every result as the tool returned it. What the model
reads is still everything the tool said, and its text to the character:

- an MCP result that is only text goes as that text, not as JSON holding it; several
  text items go one after another, a blank line between them;
- its ``structuredContent`` goes when the text already says it, and stays, after the
  text, when it doesn't;
- a result that is one text under ``result``, as ADK wraps a tool's plain answer, goes as
  that text;
- any other result object goes as the same JSON without the spaces JSON doesn't need.
  That includes an MCP result marked as an error, or holding anything but plain text (a
  picture, a resource, an annotated item): it keeps its envelope.

Content that isn't the JSON ADK writes is never touched, and a tool's own text is never
reformatted, JSON or not: a file's content has to reach the model as it is, or an edit
by exact match would miss. So a request is leaned once: what comes out is a tool's own
text, and leaning that again could take it for ADK's writing.

The same content always leans the same way, so a prompt's cached prefix stays what it
was from call to call. Each result is worked out once and remembered while it is in use
(``once_per_text.py``): a request carries every earlier result again.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from ..once_per_text import OncePerText

# Characters of results remembered at once, as they came and leaned; past this the ones
# not sent for longest go, and are worked out again if they come back.
REMEMBERED_CHARS = 8_000_000

# What a result's structured part is headed with when it follows the text.
STRUCTURED_HEADING = "structuredContent: "

# A tool result's message: the standard role, and the one ADK uses for the models that
# name it differently.
_RESULT_ROLES = frozenset({"tool", "tool_responses"})
_ENVELOPE_KEYS = frozenset({"content", "structuredContent", "isError"})
_TEXT_ITEM_KEYS = frozenset({"type", "text"})


def _tight(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _same(one: Any, other: Any) -> bool:
    """Whether two JSON values are the same data: a number is never taken for a truth
    value or another numeric kind, as Python's own comparison would."""
    try:
        return _same_exact(one, other)
    except RecursionError:
        return False


def _same_exact(one: Any, other: Any) -> bool:
    if type(one) is not type(other):
        return False
    if isinstance(one, dict):
        if len(one) != len(other):
            return False
        return all(key in other and _same_exact(value, other[key]) for key, value in one.items())
    if isinstance(one, list):
        return len(one) == len(other) and all(_same_exact(a, b) for a, b in zip(one, other))
    return bool(one == other)


def _is(text: str, value: Any) -> bool:
    """Whether a text item says this value: the text itself, or JSON of the same data."""
    if isinstance(value, str) and text == value:
        return True
    try:
        return _same(json.loads(text), value)
    except (ValueError, RecursionError):
        return False


def _says(texts: list[str], structured: Any) -> bool:
    """Whether the text already says what ``structuredContent`` holds: the same data as
    JSON in a text item, as MCP asks of a server that sends both; or, where a server
    wraps an answer that isn't an object in ``result``, that answer, in one item or with
    one item for each element of a list."""
    if any(_is(text, structured) for text in texts):
        return True
    if not isinstance(structured, dict) or set(structured) != {"result"}:
        return False
    answer = structured["result"]
    if any(_is(text, answer) for text in texts):
        return True
    return (
        isinstance(answer, list)
        and len(answer) == len(texts)
        and all(_is(text, element) for text, element in zip(texts, answer))
    )


def _mcp_text(result: dict[str, Any]) -> Optional[str]:
    """An MCP result as the text its tool wrote, when it is only text and no error."""
    items = result.get("content")
    if not isinstance(items, list) or not set(result) <= _ENVELOPE_KEYS or result.get("isError"):
        return None
    texts: list[str] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != _TEXT_ITEM_KEYS or item["type"] != "text":
            return None
        if not isinstance(item["text"], str):
            return None
        texts.append(item["text"])
    text = "\n\n".join(texts)
    structured = result.get("structuredContent")
    if structured is None or _says(texts, structured):
        return text
    return f"{text}\n\n{STRUCTURED_HEADING}{_tight(structured)}" if text.strip() else _tight(structured)


def lean_text(content: str) -> str:
    """A tool message's content, leaned; the content itself when it isn't a result object
    as ADK writes one."""
    if not content.startswith("{"):
        return content
    try:
        value = json.loads(content)
        # Only ADK's own writing of a result is rewritten: the tool's text is inside it,
        # escaped, and comes out as it went in.
        if not isinstance(value, dict) or json.dumps(value, ensure_ascii=False) != content:
            return content
    except (ValueError, RecursionError):
        return content
    text = _mcp_text(value)
    if text is None and set(value) == {"result"} and isinstance(value["result"], str):
        text = value["result"]
    # A result that says nothing keeps its shape, so the model sees that it was empty.
    return text if text is not None and text.strip() else _tight(value)


_leaned = OncePerText(lean_text, REMEMBERED_CHARS)


def lean_tool_messages(messages: list[Any]) -> list[Any]:
    """The messages with each tool result leaned; the same list when none changes.

    For messages as ADK built them, once: see the module's note on leaning twice.
    """
    sent: Optional[list[Any]] = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") not in _RESULT_ROLES:
            continue
        content = message.get("content")
        if not isinstance(content, str):
            continue
        call_id = message.get("tool_call_id")
        leaned = _leaned(call_id if isinstance(call_id, str) else None, content)
        if leaned != content:
            if sent is None:
                sent = list(messages)
            sent[index] = {**message, "content": leaned}
    return messages if sent is None else sent
