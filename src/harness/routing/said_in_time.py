"""Time limits on what a model's API said, where a limit on its bytes is not enough.

A request's own timeout is the longest gap between bytes. A router in front of a provider
keeps the connection warm while the provider is busy or stuck (comment lines on a stream,
blank lines before a whole answer), so bytes keep coming and that gap is never reached:
the call would hold its run for as long as the router cares to wait. The limits here are
on the answer: the wait for a streamed answer's next chunk, the first included, and the
whole of an answer that isn't streamed. LiteLLM yields a chunk only for something the
model said, so a comment never counts.

A wait that runs out ends as LiteLLM's ``Timeout``, the error a time limit of ours has
(``retry_policy.classify``). Giving up cancels the read under it, which closes the
connection, so nothing is left reading an answer nobody will see.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable
from typing import Any, TypeVar

import litellm

T = TypeVar("T")


def _too_quiet(model: str, seconds: float, what: str) -> litellm.Timeout:
    # Our own words: the provider's can carry a URL, and here it said nothing.
    return litellm.Timeout(
        message=f"{what} within {seconds:g}s", model=model, llm_provider="",
    )


async def in_time(work: Awaitable[T], seconds: float, model: str, what: str) -> T:
    """``work``, given up after ``seconds``. 0 or less: no limit."""
    if seconds <= 0:
        return await work
    limit = asyncio.timeout(seconds)
    try:
        async with limit:
            return await work
    except TimeoutError as error:
        # A time limit of the work's own is the work's to report.
        if not limit.expired():
            raise
        raise _too_quiet(model, seconds, what) from error


class HeardStream:
    """A streamed answer whose next chunk is waited for only so long."""

    def __init__(self, stream: Any, seconds: float, model: str) -> None:
        self._stream = stream
        self._seconds = seconds
        self._model = model

    def __aiter__(self) -> HeardStream:
        return self

    async def __anext__(self) -> Any:
        return await in_time(
            self._stream.__anext__(), self._seconds, self._model, "the model's stream said nothing more"
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def aclose(self) -> None:
        await self._stream.aclose()


def heard(stream: Any, seconds: float, model: str) -> Any:
    """``stream`` with the limit between its chunks; anything but a stream, or no limit, as it is."""
    if seconds <= 0 or not hasattr(stream, "__anext__"):
        return stream
    return HeardStream(stream, seconds, model)
