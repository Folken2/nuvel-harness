"""What goes wrong between an agent and its model's provider, made to happen on cue.

Each fault is one that real providers have. Most strike when the model makes its first call
of one of the company's tools, so the same thing goes wrong at the same place on every arm.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Optional

from starlette.responses import JSONResponse, StreamingResponse

from provider import Asked, Call, Fault, Reply, chunk, streamed, usage_of

_USAGE = usage_of(4_000, 0, 78)


@dataclass(frozen=True)
class Case:
    name: str
    make: Callable[[], Fault]
    # A model that calls a loaded tool by its own name, not through call_tool.
    own_names: bool = False
    # One long enough for the fault to strike and leave work to do.
    task: str = "vendor-spend"


def _works(asked: Asked) -> bool:
    """Whether this reply calls one of the company's tools, by whichever name."""
    return any(call.name.startswith("mcp_") or call.name == "call_tool" for call in asked.reply.calls)


def _first(times: int, happens: Callable[[Asked], Any]) -> Callable[[], Fault]:
    """``happens`` at the first call of a company tool, and again until it did ``times``."""

    def make() -> Fault:
        left = times

        def fault(asked: Asked) -> Any:
            nonlocal left
            if left and _works(asked):
                left -= 1
                return happens(asked)
            return None

        return fault

    return make


def _refusal(status: int, message: str) -> Callable[[Asked], Any]:
    return lambda asked: JSONResponse({"error": {"message": message, "code": status}}, status_code=status)


def _longest(tokens: int) -> Callable[[], Fault]:
    """A model with a context window of this many tokens."""
    refused = _refusal(400, f"This endpoint's maximum context length is {tokens} tokens. Please reduce the length of the messages")
    return lambda: lambda asked: refused(asked) if asked.prompt > tokens else None


def _empty(asked: Asked) -> Any:
    return streamed([chunk({"role": "assistant", "content": ""}), chunk({}, "stop", _USAGE), b"data: [DONE]\n\n"])


# Longer than the harness arm waits for a stream to say something (arms.py).
WARM_SECONDS = 8.0


def _kept_warm(asked: Asked) -> Any:
    """Answers at once and says nothing: only the comment lines a router sends while
    the provider behind it is busy, or stuck."""

    async def flow() -> Any:
        until = time.monotonic() + WARM_SECONDS
        while time.monotonic() < until:
            yield b": waiting for the provider\n\n"
            await asyncio.sleep(0.2)

    return StreamingResponse(flow(), media_type="text/event-stream")


def _breaks_off(asked: Asked) -> Any:
    """Some words and half a tool call, then the connection drops."""
    call = asked.reply.calls[0]
    half = {"index": 0, "id": "half", "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)[:-3]}}
    return streamed([chunk({"role": "assistant", "content": "Let me look"}), chunk({"tool_calls": [half]})], broken=True)


def _not_json(asked: Asked) -> Any:
    """Some words, then a call that ends as a whole one does, with arguments that don't parse."""
    call = asked.reply.calls[0]
    broken = {"index": 0, "id": "broken", "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)[:-1] + ', "note": "the "late" ones"'}}
    return streamed([chunk({"role": "assistant", "content": "Let me look"}), chunk({"tool_calls": [broken]}), chunk({}, "tool_calls", _USAGE), b"data: [DONE]\n\n"])


def _half_a_call(asked: Asked) -> Any:
    call = asked.reply.calls[0]
    cut = {"index": 0, "id": "cut", "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)[:-3]}}
    return streamed([chunk({"role": "assistant", "tool_calls": [cut]}), chunk({}, "length", _USAGE), b"data: [DONE]\n\n"])


def _numbers_as_text(asked: Asked) -> Any:
    def texts(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: texts(own) for key, own in value.items()}
        return str(value) if isinstance(value, int) else value

    return Reply(asked.reply.text, [Call(call.name, texts(call.arguments)) for call in asked.reply.calls])


def _undeclared(said: Callable[[list[Call]], Reply]) -> Callable[[], Fault]:
    """A call of a tool the request doesn't declare is not passed on, every time."""

    def fault(asked: Asked) -> Optional[Reply]:
        if all(call.name in asked.declared for call in asked.reply.calls):
            return None
        return said(asked.reply.calls)

    return lambda: fault


def _as_markup(calls: list[Call]) -> Reply:
    lines = [f'<invoke name="{call.name}">\n' + "".join(f'<parameter name="{key}">{value}</parameter>\n' for key, value in call.arguments.items()) + "</invoke>" for call in calls]
    return Reply("\n".join(lines))


CASES = (
    Case("nothing goes wrong", lambda: lambda asked: None),
    Case("a rate limit (429), once", _first(1, _refusal(429, "Rate limit exceeded, try again shortly"))),
    Case("overloaded (503), twice", _first(2, _refusal(503, "The model is overloaded"))),
    Case("overloaded (503), three times", _first(3, _refusal(503, "The model is overloaded"))),
    Case("the prompt outgrows the model's window", _longest(50_000), task="overdue-by-region"),
    Case("hangs up before the first word", _first(1, lambda asked: streamed([], broken=True))),
    Case("breaks off part-way, once", _first(1, _breaks_off)),
    Case("breaks off part-way, three times", _first(3, _breaks_off)),
    Case("kept warm with no answer, once", _first(1, _kept_warm)),
    Case("an empty reply, once", _first(1, _empty)),
    Case("an empty reply, three times", _first(3, _empty)),
    Case("a call cut at the output limit", _first(1, _half_a_call)),
    Case("arguments that aren't JSON, once", _first(1, _not_json)),
    Case("arguments that aren't JSON, three times", _first(3, _not_json)),
    Case("numbers sent as text", _first(1, _numbers_as_text)),
    Case("a call of an undeclared tool dropped", _undeclared(lambda calls: Reply()), own_names=True),
    Case("... or passed on as text", _undeclared(_as_markup), own_names=True),
    Case("... or dropped after some words", _undeclared(lambda calls: Reply("Now let me look that up.")), own_names=True),
)
