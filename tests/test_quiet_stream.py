"""A model API that keeps its connection warm and says nothing ends the call too, against
a real HTTP server on this machine (no network beyond localhost).

A router in front of a provider sends comment lines while it waits for the provider, so
bytes keep arriving and a limit on the gap between bytes is never reached. The limit here
is on what was said: the wait for a chunk of the answer, before the first and between two.
"""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import litellm
import pytest

from harness.routing import retry_policy
from harness.routing.client import ClientSettings, KeyedLiteLLMClient
from harness.routing.retry_policy import Kind

# The gap between bytes the client allows, never reached here: a comment comes sooner.
BYTE_LIMIT = 1.0
COMMENT_EVERY = 0.1
QUIET_LIMIT = 0.5
WARM_FOR = 5.0


def _chunk(text: str, finish: str | None = None) -> bytes:
    body = {
        "id": "c1", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


def _whole(text: str) -> bytes:
    body = {
        "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    }
    return json.dumps(body).encode()


class _Warm(BaseHTTPRequestHandler):
    """Answers 200 at once, then only comments: before any chunk, or after the first."""

    said_first = False
    # Only this many requests are kept waiting; the ones after are answered.
    silent_for = 99
    requests: list[dict]

    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        self.requests.append(asked)
        self.send_response(200)
        if not asked.get("stream"):
            # A whole answer kept warm with blank lines, which JSON allows before it.
            self.send_header("content-type", "application/json")
            self.end_headers()
            self._keep_warm(b" \n")
            self.wfile.write(_whole("late"))
            return
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        if len(self.requests) > self.silent_for:
            self.wfile.write(_chunk("Hello") + _chunk("", "stop") + b"data: [DONE]\n\n")
            return
        if self.said_first:
            self.wfile.write(_chunk("Hel"))
            self.wfile.flush()
        self._keep_warm(b": waiting for the provider\n\n")

    def _keep_warm(self, line: bytes) -> None:
        until = time.monotonic() + WARM_FOR
        try:
            while time.monotonic() < until:
                self.wfile.write(line)
                self.wfile.flush()
                time.sleep(COMMENT_EVERY)
        except OSError:
            pass  # the client gave up, which is what the tests are about


@pytest.fixture
def server():
    def serve(said_first: bool = False, silent_for: int = 99) -> tuple[str, list[dict]]:
        requests: list[dict] = []
        handler = type(
            "Handler", (_Warm,), {"said_first": said_first, "silent_for": silent_for, "requests": requests}
        )
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        httpd = ThreadingHTTPServer(("127.0.0.1", port), handler)
        httpd.daemon_threads = True
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        servers.append(httpd)
        return f"http://127.0.0.1:{port}/v1", requests

    servers: list[ThreadingHTTPServer] = []
    yield serve
    for httpd in servers:
        httpd.shutdown()
        httpd.server_close()


def _client(retries: int = 0, **limits: object) -> KeyedLiteLLMClient:
    settings = ClientSettings(
        retry=retry_policy.Settings(retries=retries, first_wait=0, max_wait=0),
        retry_budget_seconds=10 if retries else 0,
        overflow_kept_steps=1,
        request_timeout_seconds=BYTE_LIMIT,
        **limits,
    )
    return KeyedLiteLLMClient(lambda: settings)


def _ask(client: KeyedLiteLLMClient, base: str, **kwargs: object):
    messages = [{"role": "user", "content": "hi"}]
    return client.acompletion("openai/m", messages, None, api_base=base, api_key="not-a-key", **kwargs)


def test_a_stream_kept_warm_with_no_answer_times_out_as_ours(server):
    base, requests = server()
    started = time.monotonic()
    with pytest.raises(litellm.Timeout) as raised:
        asyncio.run(_ask(_client(quiet_stream_seconds=QUIET_LIMIT), base, stream=True))
    assert time.monotonic() - started < WARM_FOR - 1
    # Nothing of the answer had come, so it is the kind that may go to another route.
    assert retry_policy.classify(raised.value) is Kind.TIMED_OUT
    assert len(requests) == 1


def test_with_no_other_route_a_silent_request_is_sent_once_more(server):
    base, requests = server(silent_for=1)

    async def read() -> list[str]:
        stream = await _ask(_client(retries=2, quiet_stream_seconds=QUIET_LIMIT), base, stream=True)
        return [chunk.choices[0].delta.content or "" async for chunk in stream]

    assert "Hello" in asyncio.run(read())
    assert len(requests) == 2


def test_a_provider_that_stays_silent_is_asked_twice_and_no_more(server):
    base, requests = server()
    started = time.monotonic()
    with pytest.raises(litellm.Timeout):
        asyncio.run(_ask(_client(retries=2, quiet_stream_seconds=QUIET_LIMIT), base, stream=True))
    assert len(requests) == 2
    assert time.monotonic() - started < WARM_FOR - 1


def test_a_stream_that_goes_quiet_mid_answer_ends_instead_of_hanging(server):
    base, _ = server(said_first=True)

    async def read() -> list[str]:
        words: list[str] = []
        stream = await _ask(_client(quiet_stream_seconds=QUIET_LIMIT), base, stream=True)
        try:
            async for chunk in stream:
                words.append(chunk.choices[0].delta.content or "")
        finally:
            said.extend(words)
        return words

    said: list[str] = []
    started = time.monotonic()
    with pytest.raises(litellm.Timeout):
        asyncio.run(read())
    assert time.monotonic() - started < WARM_FOR - 1
    # What it said before it went quiet was read.
    assert said == ["Hel"]


def test_a_model_left_out_of_the_limits_is_waited_for(server):
    """An adapter that says nothing while its model writes a long tool call: the product
    names it, and its calls are ended by the limit on bytes alone."""
    base, _ = server(said_first=True)
    limits = {"quiet_stream_seconds": QUIET_LIMIT, "whole_answer_seconds": QUIET_LIMIT}

    async def read(client: KeyedLiteLLMClient) -> list[str]:
        stream = await _ask(client, base, stream=True)
        return [chunk.choices[0].delta.content or "" async for chunk in stream]

    with pytest.raises(TimeoutError):
        asyncio.run(asyncio.wait_for(read(_client(no_answer_limits_for=("openai/",), **limits)), 2.0))
    # Another provider's models keep the limits.
    with pytest.raises(litellm.Timeout):
        asyncio.run(asyncio.wait_for(read(_client(no_answer_limits_for=("other/",), **limits)), 2.0))


def test_a_time_limit_of_the_works_own_is_not_called_ours():
    from harness.routing.said_in_time import in_time

    async def work() -> None:
        raise TimeoutError("its own")

    with pytest.raises(TimeoutError, match="its own"):
        asyncio.run(in_time(work(), 5, "m", "the model said nothing"))


def test_a_whole_answer_kept_warm_past_its_limit_times_out(server):
    base, _ = server()
    started = time.monotonic()
    with pytest.raises(litellm.Timeout) as raised:
        asyncio.run(_ask(_client(whole_answer_seconds=QUIET_LIMIT), base))
    assert time.monotonic() - started < WARM_FOR - 1
    assert retry_policy.classify(raised.value) is Kind.TIMED_OUT


def test_without_the_limits_a_warm_connection_is_waited_out(server):
    """What the limits are for: the gap between bytes alone never ends such a call."""
    base, _ = server()

    async def ask() -> object:
        return await asyncio.wait_for(_ask(_client(), base, stream=True), 2.5)

    started = time.monotonic()
    with pytest.raises(TimeoutError):
        asyncio.run(ask())
    # Held well past the gap between bytes, until this test's own guard.
    assert time.monotonic() - started > 2 * BYTE_LIMIT
