"""post_capped: the answer is read only up to a size, as docs/clients.md says."""

import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from harness.clients import TooLarge, post_capped


class Chunks(httpx.AsyncByteStream):
    """A body with no declared length that records how many chunks were read."""

    def __init__(self, chunks: list[bytes]) -> None:
        self.chunks = chunks
        self.read = 0

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            self.read += 1
            yield chunk


def _client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_it_posts_the_headers_and_json_and_returns_the_body():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, content=b"picture")

    async def scenario():
        async with _client(handler) as client:
            return await post_capped(
                client, "https://api.example.test/v1", headers={"Authorization": "Bearer k"},
                json={"prompt": "a cat"}, max_bytes=100,
            )

    answer = asyncio.run(scenario())
    assert (answer.status_code, answer.body) == (200, b"picture")
    assert seen[0].method == "POST"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert json.loads(seen[0].content) == {"prompt": "a cat"}


def test_a_body_exactly_at_the_limit_is_kept():
    async def scenario():
        async with _client(lambda request: httpx.Response(200, content=b"x" * 10)) as client:
            return await post_capped(client, "https://api.example.test", headers={}, json={}, max_bytes=10)

    assert asyncio.run(scenario()).body == b"x" * 10


def test_a_declared_length_over_the_limit_raises_before_the_body_is_read():
    body = Chunks([b"x" * 10, b"x" * 10])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": "20"}, stream=body)

    async def scenario():
        async with _client(handler) as client:
            await post_capped(client, "https://api.example.test", headers={}, json={}, max_bytes=5)

    with pytest.raises(TooLarge) as raised:
        asyncio.run(scenario())
    assert (raised.value.limit, raised.value.status_code) == (5, 200)
    assert body.read == 0


def test_without_a_declared_length_it_stops_as_soon_as_the_body_passes_the_limit():
    body = Chunks([b"x" * 4, b"x" * 4, b"x" * 4, b"x" * 4])

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=body)

    async def scenario():
        async with _client(handler) as client:
            await post_capped(client, "https://api.example.test", headers={}, json={}, max_bytes=6)

    with pytest.raises(TooLarge) as raised:
        asyncio.run(scenario())
    assert raised.value.status_code == 200
    # The second chunk passes 6 bytes: the rest is never read.
    assert body.read == 2


def test_an_error_status_is_returned_not_raised():
    async def scenario():
        async with _client(lambda request: httpx.Response(429, content=b"slow down")) as client:
            return await post_capped(client, "https://api.example.test", headers={}, json={}, max_bytes=100)

    answer = asyncio.run(scenario())
    assert (answer.status_code, answer.body) == (429, b"slow down")


def test_too_large_carries_the_status_of_a_failed_answer_too():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, headers={"Content-Length": "1000"}, stream=Chunks([b"x" * 1000]))

    async def scenario():
        async with _client(handler) as client:
            await post_capped(client, "https://api.example.test", headers={}, json={}, max_bytes=10)

    with pytest.raises(TooLarge) as raised:
        asyncio.run(scenario())
    assert raised.value.status_code == 500
