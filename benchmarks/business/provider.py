"""A model provider on this machine that answers from a plan, over real HTTP.

ADK, LiteLLM and the harness talk to it as they do to a router: a request with the tools and
the messages goes out, a stream of chunks comes back. So what is measured is what is sent,
byte for byte, and nothing is paid for.

A plan is a generator: it yields the calls of one step and is given their results, and what
it returns is the answer. The provider plays the model that follows it: it makes a step's
calls, and makes them again while no results came. A tool behind the harness's gateway is
loaded with ``find_tools`` and called through ``call_tool``, as the catalog asks.

The prompt cache is worked out as a provider with explicit cache points keeps one: a prefix
is written where the request marks it, and read back from a mark at most twenty blocks on.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import socket
from collections.abc import Callable, Generator
from dataclasses import dataclass, field
from typing import Any, Optional

import litellm
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

# How many blocks back from a cache point a provider looks for an earlier write.
LOOKBACK_BLOCKS = 20
READ_PRICE, WRITE_PRICE = 0.1, 1.25
# A step whose calls keep failing is given up after this many tries.
TRIES = 6


@dataclass(frozen=True)
class Call:
    name: str
    arguments: dict[str, Any]


Plan = Generator[list[Call], list[Any], dict[str, Any]]


@dataclass
class Reply:
    """One answer of the model: words, then calls."""

    text: str = ""
    calls: list[Call] = field(default_factory=list)


@dataclass
class Asked:
    """One request as it came, for a fault to read."""

    number: int
    declared: frozenset[str]
    reply: Reply
    prompt: int


# What a fault does with a reply: a response of its own, another reply, or None to let it be.
Fault = Callable[[Asked], Any]


@dataclass
class Sent:
    """What the requests of one conversation came to, in tokens."""

    calls: int = 0
    prompt: int = 0
    read: int = 0
    written: int = 0
    fresh: int = 0
    largest: int = 0
    summaries: int = 0
    last_messages: str = ""

    @property
    def billed(self) -> float:
        """In input tokens at full price."""
        return READ_PRICE * self.read + WRITE_PRICE * self.written + self.fresh


_COUNTED: dict[str, int] = {}


def tokens_of(text: str) -> int:
    key = hashlib.sha1(text.encode()).hexdigest()
    if key not in _COUNTED:
        _COUNTED[key] = len(litellm.encoding.encode(text, disallowed_special=()))
    return _COUNTED[key]


def _unmarked(value: Any) -> tuple[Any, bool]:
    """The value without its cache points, and whether it had one."""
    if isinstance(value, dict):
        kept = {key: _unmarked(own) for key, own in value.items() if key != "cache_control"}
        return {key: own[0] for key, own in kept.items()}, "cache_control" in value or any(own[1] for own in kept.values())
    if isinstance(value, list):
        items = [_unmarked(own) for own in value]
        return [own[0] for own in items], any(own[1] for own in items)
    return value, False


def _blocks(message: dict[str, Any]) -> int:
    content = message.get("content")
    return max(1, (len(content) if isinstance(content, list) else bool(content)) + len(message.get("tool_calls") or []))


def said(content: Any) -> Any:
    """A tool result as data: the JSON a tool wrote, out of whatever envelope it came in."""
    if isinstance(content, list):
        content = "".join(part.get("text") or "" for part in content if isinstance(part, dict))
    if isinstance(content, str):
        try:
            content = json.loads(content)
        except ValueError:
            return content
    if isinstance(content, dict):
        if isinstance(content.get("content"), list):
            return said(content["content"])
        if set(content) == {"result"}:
            return said(content["result"])
    return content


def _failed(result: Any) -> bool:
    if isinstance(result, dict):
        return bool(result.get("error")) or result.get("status") == "not_loaded_yet"
    return isinstance(result, str) and result.lower().startswith(("not run", "error"))


class Provider:
    """The provider and the model behind it, for one conversation."""

    def __init__(self, plan: Plan, fault: Optional[Fault] = None, own_names: bool = False) -> None:
        self.sent = Sent()
        self._plan, self._fault = plan, fault
        # A model that calls a loaded tool by its own name, though the catalog says call_tool.
        self._own_names = own_names
        self._loaded: set[str] = set()
        self._step: Optional[list[Call]] = None
        self._answer: Optional[dict[str, Any]] = None
        self._waiting: dict[str, Call] = {}
        self._tries = 0
        self._written: set[str] = set()

    # --- the model ------------------------------------------------------------------------

    def _results(self, messages: list[dict[str, Any]]) -> Optional[list[Any]]:
        """The results of the calls under way; None when any didn't arrive or didn't work."""
        answers = {message.get("tool_call_id"): message.get("content") for message in messages if message.get("role") == "tool"}
        if not self._waiting or not all(call_id in answers for call_id in self._waiting):
            return None
        results = [said(answers[call_id]) for call_id in self._waiting]
        return None if any(map(_failed, results)) else results

    def _next(self, messages: list[dict[str, Any]], declared: frozenset[str]) -> Reply:
        results = self._results(messages)
        if results is not None and next(iter(self._waiting.values())).name == "find_tools":
            self._waiting = {}
        elif results is not None or self._step is None:
            self._waiting, self._tries = {}, 0
            try:
                self._step = next(self._plan) if results is None else self._plan.send(results)
            except StopIteration as done:
                self._answer = done.value
        if self._answer is not None:
            return Reply(f"Here is what I found.\n\nRESULT: {json.dumps(self._answer)}")
        self._tries += 1
        if self._tries > TRIES:
            return Reply("I couldn't get the tools to work.")
        assert self._step is not None
        apart = [call for call in self._step if call.name not in declared]
        if apart and "find_tools" in declared:
            new = sorted({call.name for call in apart} - self._loaded)
            if new:
                self._loaded.update(new)
                return Reply(calls=[Call("find_tools", {"query": "select:" + ",".join(new)})])
        if self._own_names or "call_tool" not in declared:
            return Reply(calls=list(self._step))
        return Reply(calls=[call if call.name in declared else Call("call_tool", {"name": call.name, "arguments": call.arguments}) for call in self._step])

    # --- the wire -------------------------------------------------------------------------

    def _count(self, body: dict[str, Any]) -> tuple[int, int]:
        """This request's tokens, and those read from the cache; both added to ``sent``."""
        segments = [(body.get("tools") or [], 1), *((message, _blocks(message)) for message in body["messages"])]
        running, digest, at = 0, hashlib.sha1(), []
        for segment, blocks in segments:
            plain, marked = _unmarked(segment)
            if isinstance(plain, dict) and isinstance(plain.get("content"), str):
                # A cache point turns a text into a list of one block: the same to a provider.
                plain = {**plain, "content": [{"type": "text", "text": plain["content"]}]}
            text = json.dumps(plain, ensure_ascii=False)
            running += tokens_of(text)
            digest.update(text.encode())
            at.append((digest.hexdigest(), running, blocks, marked))
        read = marked_to = 0
        for index, (_, upto, _, marked) in enumerate(at):
            if not marked:
                continue
            marked_to, passed = upto, 0
            for key, before, blocks, _ in reversed(at[: index + 1]):
                if key in self._written:
                    read = max(read, before)
                    break
                passed += blocks
                if passed >= LOOKBACK_BLOCKS:
                    break
        self._written.update(key for key, _, _, marked in at if marked)
        sent = self.sent
        sent.calls += 1
        sent.prompt += running
        sent.read += read
        sent.written += max(0, marked_to - read)
        sent.fresh += running - max(marked_to, read)
        sent.largest = max(sent.largest, running)
        sent.last_messages = json.dumps(body["messages"], ensure_ascii=False)
        return running, read

    async def answer(self, request: Request) -> Response:
        body = await request.json()
        if not body.get("tools"):
            # Only a compaction asks with no tools.
            self.sent.summaries += 1
            return respond(body, Reply("Summary of the work so far."), 0, 0, "summary")[0]
        prompt, read = self._count(body)
        declared = frozenset(tool["function"]["name"] for tool in body["tools"])
        reply = self._next(body["messages"], declared)
        if self._fault is not None:
            changed = self._fault(Asked(self.sent.calls, declared, reply, prompt))
            if isinstance(changed, Response):
                self._waiting = {}
                return changed
            if isinstance(changed, Reply):
                reply = changed
        response, ids = respond(body, reply, prompt, read, f"c{self.sent.calls}")
        self._waiting = dict(zip(ids, reply.calls))
        return response


def chunk(delta: dict[str, Any], finish: Optional[str] = None, usage: Optional[dict[str, Any]] = None) -> bytes:
    body: dict[str, Any] = {"id": "scripted", "object": "chat.completion.chunk", "created": 0, "model": "scripted",
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage is not None:
        body["usage"] = usage
    return b"data: " + json.dumps(body).encode() + b"\n\n"


def usage_of(prompt: int, read: int, output: int) -> dict[str, Any]:
    return {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output, "prompt_tokens_details": {"cached_tokens": read}}


def respond(body: dict[str, Any], reply: Reply, prompt: int, read: int, prefix: str) -> tuple[Response, list[str]]:
    """The reply as the API gives it, streamed or whole, and the ids of its calls."""
    ids = [f"{prefix}_{index}" for index in range(len(reply.calls))]
    calls = [{"index": index, "id": call_id, "type": "function", "function": {"name": call.name, "arguments": json.dumps(call.arguments)}}
             for index, (call_id, call) in enumerate(zip(ids, reply.calls))]
    finish = "tool_calls" if calls else "stop"
    usage = usage_of(prompt, read, tokens_of(reply.text + json.dumps(calls)))
    if not body.get("stream"):
        message = {"role": "assistant", "content": reply.text or None, **({"tool_calls": calls} if calls else {})}
        return JSONResponse({"id": "scripted", "object": "chat.completion", "created": 0, "model": "scripted", "usage": usage,
                             "choices": [{"index": 0, "message": message, "finish_reason": finish}]}), ids
    parts = [chunk({"role": "assistant", "content": reply.text})] if reply.text else []
    parts += [chunk({"role": "assistant", "tool_calls": [call]}) for call in calls]
    parts += [chunk({}, finish, usage), b"data: [DONE]\n\n"]
    return streamed(parts), ids


def streamed(parts: list[bytes], broken: bool = False) -> Response:
    async def flow() -> Any:
        for part in parts:
            yield part
        if broken:
            raise ConnectionError("the scripted provider hangs up here")

    return StreamingResponse(flow(), media_type="text/event-stream")


class Server:
    """Serves whichever provider is current, on a free port of this machine."""

    def __init__(self) -> None:
        self.provider: Optional[Provider] = None
        self._socket = socket.socket()
        self._socket.bind(("127.0.0.1", 0))
        app = Starlette(routes=[Route("/v1/chat/completions", self._answer, methods=["POST"])])
        self._server = uvicorn.Server(uvicorn.Config(app, log_level="critical", lifespan="off"))
        self._running: Optional[asyncio.Task[None]] = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._socket.getsockname()[1]}/v1"

    async def _answer(self, request: Request) -> Response:
        assert self.provider is not None
        return await self.provider.answer(request)

    async def __aenter__(self) -> "Server":
        self._running = asyncio.create_task(self._server.serve(sockets=[self._socket]))
        while not self._server.started:
            await asyncio.sleep(0.01)
        return self

    async def __aexit__(self, *_: Any) -> None:
        self._server.should_exit = True
        assert self._running is not None
        await self._running
