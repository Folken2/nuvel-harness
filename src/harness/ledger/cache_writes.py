"""A prompt-cache write the provider reported, put where ADK reads it.

LiteLLM keeps the count in ``usage.prompt_tokens_details.cache_write_tokens`` (the
OpenAI naming, which some routers answer in). ADK's LiteLLM model reads
only ``cache_creation_input_tokens`` and ``cache_write_input_tokens`` at the top of the
usage, so a write reported nested never reaches the response: the ledger records none
and the turn's cache line says nothing was written. The count is copied to the top of
the usage of a whole answer and of each streamed chunk, before ADK reads it.
"""

from __future__ import annotations

from typing import Any

_TOP = "cache_creation_input_tokens"


def name_cache_writes(response: Any) -> Any:
    """``response`` with its nested cache-write count also at the top of its usage."""
    usage = getattr(response, "usage", None)
    if usage is None or isinstance(getattr(usage, _TOP, None), int):
        return response
    written = getattr(getattr(usage, "prompt_tokens_details", None), "cache_write_tokens", None)
    if isinstance(written, int):
        setattr(usage, _TOP, written)
    return response


class NamedStream:
    """A streamed answer whose chunks carry their cache-write count where ADK reads it."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def __aiter__(self) -> "NamedStream":
        return self

    async def __anext__(self) -> Any:
        return name_cache_writes(await self._stream.__anext__())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)

    async def aclose(self) -> None:
        await self._stream.aclose()


def named(response: Any) -> Any:
    """A whole answer or a stream, with its cache writes named for ADK."""
    if hasattr(response, "__anext__"):
        return NamedStream(response)
    return name_cache_writes(response)
