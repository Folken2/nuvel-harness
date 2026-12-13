"""The moving cache point stays on a message the next request sends again.

First the rule (context/cache_points.py), then through the client and LiteLLM to a local
server standing in for a provider that caches a marked prefix, where what counts is the
request's own bytes.
"""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from harness.context.cache_points import steady_cache_points, with_lookback_point
from harness.routing import retry_policy
from harness.routing.client import ClientSettings, KeyedLiteLLMClient

ADK_POINTS = [
    {"location": "message", "role": "system", "control": {"type": "ephemeral"}},
    {"location": "message", "index": -1, "control": {"type": "ephemeral"}},
]


def _call(call_id: str) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "look", "arguments": "{}"}}],
    }


def _result(call_id: str) -> dict:
    return {"role": "tool", "tool_call_id": call_id, "content": "a page"}


PICTURE = {
    "role": "user",
    "content": [
        {"type": "text", "text": "page 1:"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
    ],
}
SYSTEM = {"role": "system", "content": "Be brief."}
ASKED = {"role": "user", "content": "Look at page 1"}


def test_a_request_ending_in_a_tool_result_or_the_persons_message_keeps_its_points():
    after_result = [SYSTEM, ASKED, _call("c1"), _result("c1")]
    assert steady_cache_points(after_result, ADK_POINTS) == ADK_POINTS
    after_reply = [SYSTEM, ASKED, {"role": "assistant", "content": "Done."}, ASKED]
    assert steady_cache_points(after_reply, ADK_POINTS) == ADK_POINTS
    assert steady_cache_points([SYSTEM, ASKED], ADK_POINTS) == ADK_POINTS


def test_messages_after_the_last_tool_result_move_the_last_point_onto_that_result():
    messages = [SYSTEM, ASKED, _call("c1"), _result("c1"), _result("c2"), PICTURE, ASKED]
    moved = steady_cache_points(messages, ADK_POINTS)

    assert moved[0] == ADK_POINTS[0]
    assert moved[1] == {**ADK_POINTS[1], "index": 4}
    assert ADK_POINTS[1]["index"] == -1


def test_points_it_doesnt_know_are_left_as_they_are():
    messages = [SYSTEM, ASKED, _call("c1"), _result("c1"), PICTURE]
    own = [{"location": "message", "index": 1, "control": {"type": "ephemeral"}}, {"location": "tool_config"}]
    assert steady_cache_points(messages, own) == own
    assert steady_cache_points(messages, None) is None
    assert steady_cache_points([], ADK_POINTS) == ADK_POINTS


def test_a_point_marks_where_the_step_before_ended_so_a_wide_step_still_reads_it():
    calls = {"role": "assistant", "content": None, "tool_calls": [_call(f"c{i}")["tool_calls"][0] for i in range(12)]}
    messages = [SYSTEM, ASKED, _call("a"), _result("a"), calls, *(_result(f"c{i}") for i in range(12))]

    points = with_lookback_point(messages, ADK_POINTS)

    assert points[:2] == ADK_POINTS
    assert points[2] == {"location": "message", "index": 3, "control": {"type": "ephemeral"}}


def test_no_lookback_point_where_there_is_no_step_before_or_no_room():
    assert with_lookback_point([SYSTEM, ASKED], ADK_POINTS) == ADK_POINTS
    assert with_lookback_point([SYSTEM, {"role": "assistant", "content": "Hi"}], ADK_POINTS) == ADK_POINTS
    full = ADK_POINTS + [{"location": "message", "index": 1, "control": {}}, {"location": "message", "index": 2, "control": {}}]
    assert with_lookback_point([SYSTEM, ASKED, _call("a"), _result("a"), _call("b"), _result("b")], full) == full
    assert with_lookback_point([SYSTEM, ASKED], None) is None


def test_the_lookback_point_never_lands_on_an_assistant_message():
    points = [{"location": "message", "index": -1, "control": {"type": "ephemeral"}}]
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]

    assert with_lookback_point(messages, points) == points



# Through the client


class _Provider(BaseHTTPRequestHandler):
    bodies: list = []

    def log_message(self, *args: object) -> None:
        pass

    def do_POST(self) -> None:
        self.bodies.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
        answer = {
            "id": "a", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 9, "completion_tokens": 1, "total_tokens": 10},
        }
        payload = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def provider():
    handler = type("Handler", (_Provider,), {"bodies": []})
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", handler.bodies
    httpd.shutdown()
    httpd.server_close()


def _marked(body: dict) -> list[int]:
    found = []
    for index, message in enumerate(body["messages"]):
        content = message.get("content")
        blocks = content if isinstance(content, list) else []
        if message.get("cache_control") or any(isinstance(b, dict) and b.get("cache_control") for b in blocks):
            found.append(index)
    return found


def _send(base: str, messages: list) -> None:
    settings = ClientSettings(
        retry=retry_policy.Settings(retries=0, first_wait=0, max_wait=0),
        retry_budget_seconds=0,
        overflow_kept_steps=1,
    )
    client = KeyedLiteLLMClient(lambda: settings)
    asyncio.run(
        client.acompletion(
            "openrouter/anthropic/claude-test",
            messages,
            None,
            api_base=base,
            api_key="not-a-key",
            cache_control_injection_points=ADK_POINTS,
        )
    )


def _unmarked(value):
    if isinstance(value, dict) and isinstance(value.get("content"), str):
        value = {**value, "content": [{"type": "text", "text": value["content"]}]}
    if isinstance(value, dict):
        return {k: _unmarked(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_unmarked(v) for v in value]
    return value


def test_the_provider_gets_the_point_on_the_result_not_on_the_picture_sent_once(provider):
    base, bodies = provider
    with_picture = [SYSTEM, ASKED, _call("c1"), _result("c1"), PICTURE]
    _send(base, with_picture)
    _send(base, [SYSTEM, ASKED, _call("c1"), _result("c1"), _call("c2"), _result("c2")])

    first, second = bodies
    assert _marked(first) == [0, 1, 3]
    assert _marked(second) == [0, 3, 5]
    assert _unmarked(second["messages"][:4]) == _unmarked(first["messages"][:4])
