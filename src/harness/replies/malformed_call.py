"""A tool call whose arguments aren't a JSON object: the model is asked for it again.

Nothing can run from it, and a run ends on the error it is reported as
(``MALFORMED_FUNCTION_CALL``). The model that wrote it usually gets it right once told, so
the reply gets a note (``agent_note.py``), twice running at most; the reply after that keeps
its error, and the run ends with it.

ADK's model client leaves the broken call out. A whole reply keeps its text and its other
calls, and those are taken out too: the model is asked for all of them again, as with a
stream, where the client drops every call once one is broken. A stream ends in two: its
text alone, then the error with no content. What tells that text apart from an answer is
the partial call the stream sent while it wrote the arguments (``text_before``).
"""

from __future__ import annotations

from google.adk.models import LlmResponse
from google.genai import types

KIND = "malformed_call"

NOTE = (
    "Your last reply had a tool call whose arguments were not a valid JSON object, so none "
    "of that reply's tool calls ran. Make them again, each with its arguments as one complete "
    "JSON object: every string closed, and quotes, backslashes and line breaks inside it "
    "escaped."
)

_MALFORMED = types.FinishReason.MALFORMED_FUNCTION_CALL


def is_malformed(response: LlmResponse) -> bool:
    return not response.partial and _MALFORMED in (response.error_code, response.finish_reason)


def text_before(response: LlmResponse, call_streamed: bool) -> bool:
    """The text a stream sends on its own, before the error its broken call ends in.
    ``call_streamed``: this model call's stream was writing a tool call."""
    if response.partial or response.error_code or not call_streamed:
        return False
    parts = (response.content.parts if response.content else None) or []
    return bool(parts) and not any(part.function_call for part in parts)


def drop_calls(response: LlmResponse) -> None:
    """In place: the reply's other calls go, and its text stays."""
    if response.content and response.content.parts:
        response.content.parts = [part for part in response.content.parts if not part.function_call]


def drop_reasoning_alone(response: LlmResponse) -> None:
    """In place: reasoning that led only to the broken call goes. Signed, it would be sent
    back as a turn of its own, and a provider refuses a turn that is nothing but reasoning."""
    if response.content and all(part.thought for part in response.content.parts or []):
        response.content.parts = []


def clear_error(response: LlmResponse) -> None:
    """In place: the model is asked again, so this is not the error that ends the run."""
    response.error_code = None
    response.error_message = None
    response.finish_reason = types.FinishReason.STOP
