"""What a refusal carries still reaches the retry policy through LiteLLM, over real HTTP:
which part of an error it keeps, and where, changes between its releases."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Iterator

import litellm
import pytest

from harness.routing.retry_policy import Kind, classify, server_delay


@contextmanager
def _refusing(status: int, error: dict[str, Any]) -> Iterator[str]:
    """A provider on this machine that answers every request with this error."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            body = json.dumps({"error": error}).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "9")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def _refusal(status: int, error: dict[str, Any]) -> Exception:
    with _refusing(status, error) as url, pytest.raises(Exception) as raised:
        asyncio.run(
            litellm.acompletion(
                model="openrouter/a/b", messages=[{"role": "user", "content": "x"}],
                api_base=url, api_key="k", stream=True, num_retries=0, max_retries=0,
            )
        )
    return raised.value


@pytest.mark.parametrize("status", [408, 429, 500, 502, 503, 504, 529])
def test_the_wait_a_router_names_wins_over_the_header(status):
    error = _refusal(
        status,
        {"message": "Provider returned error", "code": status, "metadata": {"raw": "busy", "retry_after_seconds": 0.25}},
    )
    assert server_delay(error) == 0.25


def test_a_quota_named_only_by_its_code_is_a_quota():
    error = _refusal(
        429, {"message": "Provider returned error", "code": 429, "metadata": {"error_type": "insufficient_quota"}}
    )
    assert classify(error) is Kind.QUOTA
