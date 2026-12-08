"""What the harness reads of a tool result, worked out once per result.

Several pieces look at every tool result of a run again and again: whether a call came
back the same as last time (runs/loop_guard.py), which results are old and large enough
to go out as previews (context/old_results.py), whether a prompt still starts as the last
one did (context/prefix_watch.py). Each needs the result as text and a digest of it. A
run's results only grow in number, so reading them all at every step costs more at every
step, and most of a long run's time in the harness went there.

A result doesn't change once the tool has returned it, and a request shares it with the
session's event, as ADK builds requests: the parts are copied, their payloads are not.
So what is read of a result is kept beside the result object (``once_per_object.py``),
and a result that is a new object at every request (one whose id ADK made up and strips)
is read each time, as before.

The text is the result as JSON with its keys in order, so two results with the same
content read the same whatever order their keys came in.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from google.genai import types

from .once_per_object import OncePerObject

# How much of a result's start is kept, for whoever shows it shortened.
START_CHARS = 200


@dataclass(frozen=True)
class ResultText:
    """A result's text, without the text: its length, its start and two digests."""

    chars: int
    start: str
    # Of the text alone: the same for two calls that came back the same.
    digest: str
    # Of the call's id, the tool's name and the text: one result of one call.
    call_digest: str


def text_of(response: Any) -> str:
    """A result as the text it is compared and counted by."""
    return json.dumps(response, default=str, ensure_ascii=False, sort_keys=True)


def _read(result: types.FunctionResponse) -> ResultText:
    text = text_of(result.response)
    data = text.encode()
    of_call = hashlib.sha256(f"{result.id or ''}\x00{result.name or ''}\x00".encode())
    of_call.update(data)
    return ResultText(
        chars=len(text),
        start=text[:START_CHARS],
        digest=hashlib.sha256(data).hexdigest(),
        call_digest=of_call.hexdigest(),
    )


def shape(result: types.FunctionResponse) -> tuple[Any, ...]:
    """What a reading of a result is checked against at every look
    (``once_per_object.py``): its call, its tool and what came back."""
    response = result.response
    if isinstance(response, dict):
        return (result.id, result.name, id(response), *map(id, response.values()))
    return (result.id, result.name, id(response))


# What a tool result reads as; worked out the first time that result is seen.
read: OncePerObject[types.FunctionResponse, ResultText] = OncePerObject(_read, shape)
