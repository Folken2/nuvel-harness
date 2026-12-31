"""A streamed reply that breaks off part-way is asked for again (``routing/ask_again.py``),
through ADK's own model, the client and LiteLLM, against a local server that breaks it."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import Iterator
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from typing import Any

import litellm
import pytest
from google.adk.models import LlmRequest, LlmResponse
from google.genai import types

from harness import wire_names
from harness.billing.pricing import (
    CUT_OFF,
    DEFAULT_ESTIMATE_INPUT_TOKENS,
    ESTIMATED_ON_ABORT,
    FallbackRates,
    price_aborted,
)
from harness.ledger import MODEL, REGISTRY, Kind, meter
from harness.ledger.context import LedgerContext, RunLedger, set_run_ledger
from harness.ledger.writer import LedgerWriter, install
from harness.plugins import BadRepliesPlugin
from harness.routing import AskAgainLiteLlm, ClientSettings, KeyedLiteLLMClient, retry_policy
from harness.runs.retry_window import RetryWindow, use_window

SECRET = "sk-never-in-a-log"


def _chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "g", "object": "chat.completion.chunk", "created": 1, "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


def _said(*words: str) -> list[Any]:
    return [_chunk({"role": "assistant", "content": word}) for word in words]


DROP = "drop"  # the connection is cut
END = "end"  # the stream ends with no last chunk
WHOLE = [_chunk({}, "stop"), "[DONE]"]
HALF_A_CALL = _chunk({"tool_calls": [
    {"index": 0, "id": "c1", "type": "function", "function": {"name": "look", "arguments": '{"at": "ha'}}
]})
FAILED = {"error": {"code": 502, "message": f"Provider failed {SECRET}"}, "choices": []}


class _Provider:
    """Each request takes the next script: the stream's lines, or a status to refuse with."""

    def __init__(self, scripts: list[Any]) -> None:
        self.requests: list[dict[str, Any]] = []
        provider = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: object) -> None: ...

            def _send(self, data: bytes) -> None:
                self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                self.wfile.flush()

            def do_POST(self) -> None:
                provider.requests.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
                script = scripts[min(len(provider.requests), len(scripts)) - 1]
                self.close_connection = True
                if isinstance(script, int):
                    body = json.dumps({"error": {"message": "no", "code": script}}).encode()
                    self.send_response(script)
                    self.send_header("content-length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("transfer-encoding", "chunked")
                self.end_headers()
                for line in script:
                    if line == DROP:
                        self.connection.shutdown(2)
                        return
                    if line == END:
                        break
                    self._send(b"data: " + (line if isinstance(line, str) else json.dumps(line)).encode() + b"\n\n")
                self.wfile.write(b"0\r\n\r\n")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def provider() -> Iterator[Any]:
    made: list[_Provider] = []

    def serve(*scripts: Any) -> _Provider:
        made.append(_Provider(list(scripts)))
        return made[-1]

    yield serve
    for one in made:
        one.close()


@pytest.fixture(autouse=True)
def clean() -> Iterator[None]:
    yield
    install(None)
    set_run_ledger(None)
    use_window(None)


def _model(provider: _Provider, again: int = 3, client_retries: int = 0) -> AskAgainLiteLlm:
    settings = ClientSettings(retry_policy.Settings(client_retries, 0, 0), 10, 1)
    return AskAgainLiteLlm(
        "openai/m",
        ask_again=lambda: retry_policy.Settings(again, 0, 0),
        llm_client=KeyedLiteLLMClient(lambda: settings),
        api_base=provider.url,
        api_key="k",
    )


async def _read(model: AskAgainLiteLlm, into: list[LlmResponse], stream: bool = True) -> None:
    request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="hi")])])
    async for response in model.generate_content_async(request, stream=stream):
        into.append(response)


def _ask(model: AskAgainLiteLlm, **kwargs: Any) -> list[LlmResponse]:
    got: list[LlmResponse] = []
    asyncio.run(_read(model, got, **kwargs))
    return got


def _text(response: LlmResponse) -> str:
    return "".join(part.text or "" for part in (response.content.parts if response.content else None) or [])


def _restarts(responses: list[LlmResponse]) -> list[int]:
    return [i for i, r in enumerate(responses) if (r.custom_metadata or {}).get(wire_names.ANSWER_RESTARTED)]


# LiteLLM before 1.109 takes a stream that ends with no last chunk for a finished answer.
TELLS_AN_EARLY_END = tuple(int(n) for n in version("litellm").split(".")[:2]) >= (1, 109)


@pytest.mark.parametrize(
    "ending",
    [
        pytest.param(DROP, id="dropped"),
        pytest.param(END, id="ended early", marks=pytest.mark.skipif(not TELLS_AN_EARLY_END, reason="LiteLLM < 1.109")),
        pytest.param(FAILED, id="the provider failed"),
    ],
)
def test_a_reply_that_breaks_off_is_asked_for_again_whole(provider, ending):
    server = provider([*_said("Hel"), ending], [*_said("Hello", " there"), *WHOLE])
    got = _ask(_model(server))
    # The person's client drops "Hel" at the mark; what stands is the new reply alone.
    assert [_text(r) for r in got if r.partial and _text(r)] == ["Hel", "Hello", " there"]
    assert _restarts(got) == [1]
    whole = [r for r in got if not r.partial]
    assert [_text(r) for r in whole] == ["Hello there"]
    assert server.requests[0]["messages"] == server.requests[1]["messages"]


def test_a_half_written_call_is_void_and_the_new_one_is_whole(provider):
    call = json.loads(json.dumps(HALF_A_CALL))
    call["choices"][0]["delta"]["tool_calls"][0]["function"]["arguments"] = '{"at": "home"}'
    server = provider([*_said("Let me"), HALF_A_CALL, DROP], [call, _chunk({}, "tool_calls"), "[DONE]"])
    whole = [r for r in _ask(_model(server)) if not r.partial]
    calls = [part.function_call for r in whole for part in r.content.parts if part.function_call]
    assert [(c.name, c.args) for c in calls] == [("look", {"at": "home"})]


def test_it_asks_again_as_often_as_it_is_told_and_then_the_break_is_raised(provider):
    server = provider([*_said("Hel"), DROP])
    got: list[LlmResponse] = []
    with pytest.raises(litellm.exceptions.MidStreamFallbackError):
        asyncio.run(_read(_model(server, again=3), got))
    assert len(server.requests) == 4
    # Each new attempt voids the one before, so the last half is what stands.
    assert [_text(r) for r in got] == ["Hel"] * 4 and _restarts(got) == [1, 2, 3]


def test_a_break_before_the_first_word_needs_no_mark(provider):
    server = provider([_chunk({"role": "assistant", "content": ""}), DROP], [*_said("Hello"), *WHOLE])
    got = _ask(_model(server))
    assert len(server.requests) == 2 and _restarts(got) == []


def test_when_no_new_reply_comes_the_half_that_did_is_never_called_void(provider):
    server = provider([*_said("Hel"), DROP], 500)
    got: list[LlmResponse] = []
    with pytest.raises(Exception):
        asyncio.run(_read(_model(server), got))
    # The client gave the second request up itself, so it isn't tried three more times.
    assert len(server.requests) == 2
    assert [_text(r) for r in got] == ["Hel"] and _restarts(got) == []


def test_a_request_turned_away_is_the_clients_to_retry(provider):
    server = provider(500)
    with pytest.raises(Exception):
        _ask(_model(server, again=3, client_retries=1))
    assert len(server.requests) == 2


def test_no_retries_is_as_before(provider):
    server = provider([*_said("Hel"), DROP])
    with pytest.raises(litellm.exceptions.MidStreamFallbackError):
        _ask(_model(server, again=0))
    assert len(server.requests) == 1


def test_an_answer_that_is_not_streamed_is_the_clients_alone(provider):
    server = provider(503)
    with pytest.raises(Exception):
        _ask(_model(server), stream=False)
    assert len(server.requests) == 1


def test_a_run_past_its_time_ceiling_asks_no_more(provider):
    server = provider([*_said("Hel"), DROP])

    async def go() -> None:
        use_window(RetryWindow(deadline=time.monotonic() - 1, wait_left=100))
        await _read(_model(server), [])

    with pytest.raises(litellm.exceptions.MidStreamFallbackError):
        asyncio.run(go())
    assert len(server.requests) == 1


def test_a_reader_that_stops_reading_asks_nothing_again(provider):
    server = provider([*_said("Hel", "lo"), *WHOLE])

    async def go() -> None:
        request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="hi")])])
        replies = _model(server).generate_content_async(request, stream=True)
        await anext(replies)
        await replies.aclose()

    asyncio.run(go())
    assert len(server.requests) == 1


def test_the_log_never_has_the_providers_words(provider, caplog):
    server = provider([*_said("Hel"), FAILED], [*_said("Hello"), *WHOLE])
    with caplog.at_level(logging.WARNING, logger="harness"):
        _ask(_model(server))
    said = [r.getMessage() for r in caplog.records if r.name.startswith("harness")]
    assert any("broke off" in line for line in said) and SECRET not in " ".join(said)



@pytest.mark.parametrize(
    ("error", "again"),
    [
        (litellm.RateLimitError("slow down", "p", "m"), True),
        (litellm.Timeout("the model's stream said nothing more within 3s", "m", ""), True),
        (litellm.APIConnectionError("Overloaded", "p", "m"), True),
        (litellm.RateLimitError("Insufficient credits", "p", "m"), False),
        (litellm.AuthenticationError("no", "p", "m"), False),
        (litellm.ContentPolicyViolationError("no", "m", "p"), False),
        (ValueError("a bug of ours"), False),
    ],
    ids=["rate limit", "went quiet", "overloaded", "out of credit", "refused key", "content", "a bug"],
)
def test_which_breaks_are_worth_asking_again(error, again):
    assert retry_policy.lifts_mid_answer(error) is again


class _Prices:
    async def rates(self, *_: Any, **__: Any) -> None:
        return None

    async def fallback_rates(self) -> FallbackRates:
        return FallbackRates()


class _Store:
    def __init__(self) -> None:
        self.started: list[str] = []
        self.settled: dict[str, dict[str, Any]] = {}

    async def start(self, values: dict[str, Any]) -> bool:
        self.started.append(values["idempotency_key"])
        return True

    async def settle(self, key: str, values: dict[str, Any]) -> None:
        self.settled[key] = values


def test_each_ask_is_one_more_attempt_of_the_same_call_and_a_broken_one_is_charged(provider, monkeypatch):
    monkeypatch.setattr(REGISTRY, "_kinds", {MODEL: Kind("agent.model_call", "model", "chat", "assistant_response")})
    server = provider([*_said("Hel"), DROP], [*_said("Hel"), DROP], [*_said("Hello"), *WHOLE])
    store = _Store()

    async def go() -> None:
        writer = LedgerWriter(store, _Prices())
        install(writer)
        run = RunLedger(context=LedgerContext(interaction_id="i", run_id="r"), rates=None, requested_model=None)
        set_run_ledger(run)
        got: list[LlmResponse] = []
        await _read(_model(server), got)
        meter.finish(got[-1])
        # The call after it has the next index: a resumed run counts the same.
        meter.new_call()
        meter.begin_attempt("openai/m")
        await writer.drain(run)

    asyncio.run(go())
    indexes = [key.split(":")[-2:] for key in store.started]
    assert indexes == [["0", "0"], ["0", "1"], ["0", "2"], ["1", "0"]]
    broken = [store.settled[key] for key in store.started[:2]]
    assert [row["status"] for row in broken] == ["failed", "failed"]
    assert {row["cost_source"] for row in broken} == {ESTIMATED_ON_ABORT}
    # Three letters came, so one token is charged and not the length of a full answer.
    short = price_aborted(outcome=CUT_OFF, rates=None, estimate=(DEFAULT_ESTIMATE_INPUT_TOKENS, 1)).cost_usd
    assert [Decimal(row["cost_usd"]) for row in broken] == [short, short]


def test_a_call_written_before_the_break_is_not_held_against_the_new_reply():
    """The new reply is text cut at the output limit: without the mark it would read as a
    call that was dropped, and the model would be asked for a call it never made."""
    from types import SimpleNamespace

    plugin = BadRepliesPlugin()
    context: Any = SimpleNamespace(invocation_id="r", agent_name="a", state={})
    called = types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(name="look"))])

    async def go(restarted: bool) -> bool:
        await plugin.before_model_callback(callback_context=context, llm_request=LlmRequest())
        await plugin.after_model_callback(callback_context=context, llm_response=LlmResponse(partial=True, content=called))
        mark = {wire_names.ANSWER_RESTARTED: True} if restarted else None
        said = types.Content(role="model", parts=[types.Part(text="So")])
        await plugin.after_model_callback(
            callback_context=context, llm_response=LlmResponse(partial=True, content=said, custom_metadata=mark)
        )
        going = plugin._calls.of(context)
        return going is not None and going.streamed_call

    assert asyncio.run(go(restarted=False)) is True
    assert asyncio.run(go(restarted=True)) is False
