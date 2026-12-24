"""A tool call the model wrote out as text: nothing ran, and the turn would end there.

Models write calls in a markup of their own, which the provider turns into real tool
calls. Now and then one gets through: the provider misses it, or the model writes the
markup slightly wrong. The reply is then plain text, so ADK ends the turn, with the markup
as the person's answer. Open-weight models behind a router do it most.

Such a reply gets a note asking for the call again (``agent_note.py``), and loses the
markup, so the next request doesn't hold an example of the mistake. The call is never
worked out from the text and run: half-written arguments would run with it.

A reply only counts when the markup is the last thing in it, outside a code block. An
answer that explains the markup, or quotes some and goes on, is an answer.
"""

from __future__ import annotations

import re
from typing import Optional

from google.adk.models import LlmResponse
from google.genai import types

KIND = "written_call"

NOTE = (
    "Your last reply wrote a tool call out as text, so nothing ran. Make the call again as a "
    "real tool call, and don't write its markup in your reply."
)

_FENCED = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_OPENS = re.compile(
    r"<｜[^｜<>]{2,40}｜"  # DeepSeek's special tokens
    r"|<\|(?:tool_call|tool_calls|python_tag|channel)[^|<>]*\|>"
    r"|<tool_call>|<function=\w|<(?:antml:)?function_calls>|<(?:antml:)?invoke\s+name="
    r"|\[TOOL_CALLS\]"
)
_ENDS = (">", "}", "]")


def _starts_at(text: str) -> Optional[int]:
    # Blanked, not removed, so a position in one is the same position in the other.
    outside = _FENCED.sub(lambda block: " " * len(block.group()), text)
    found = _OPENS.search(outside)
    if found is None or not outside.rstrip().endswith(_ENDS):
        return None
    return found.start()


def take_out(response: LlmResponse) -> bool:
    """Whether the reply ends in a call written as text. If so the markup is taken out of
    it, in place; what the reply said before stays."""
    parts = response.content.parts if response.content else None
    if response.partial or response.error_code or not parts or any(part.function_call for part in parts):
        return False
    spoken = [index for index, part in enumerate(parts) if part.text and not part.thought]
    if not spoken:
        return False
    text = "".join(parts[index].text or "" for index in spoken)
    start = _starts_at(text)
    if start is None:
        return False
    before = text[:start].rstrip()
    kept = [part for part in parts if part.thought or not part.text]
    assert response.content is not None
    # A new content: the parts may be the stream's own.
    response.content = types.Content(role="model", parts=[*kept, *([types.Part(text=before)] if before else [])])
    return True
