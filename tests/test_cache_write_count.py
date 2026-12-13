"""A cache write the provider reports nested reaches the response's usage, whole or streamed."""

from __future__ import annotations

import asyncio
from typing import Any

import litellm
import pytest
from google.adk.models import LlmRequest, lite_llm
from google.adk.models.lite_llm import LiteLlm
from google.genai import types
from litellm.types.utils import Delta, StreamingChoices

from harness.ledger.client import MeteredLiteLLMClient


def _usage() -> litellm.Usage:
    return litellm.Usage(
        prompt_tokens=1000,
        completion_tokens=5,
        total_tokens=1005,
        prompt_tokens_details={"cached_tokens": 600, "cache_write_tokens": 300},
    )


def _whole() -> litellm.ModelResponse:
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}], usage=_usage()
    )


async def _streamed():
    yield litellm.ModelResponseStream(choices=[StreamingChoices(delta=Delta(content="hi"))])
    yield litellm.ModelResponseStream(choices=[StreamingChoices(delta=Delta(), finish_reason="stop")], usage=_usage())


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> None:
    async def answer(self: Any, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        return _streamed() if kwargs.get("stream") else _whole()

    monkeypatch.setattr(lite_llm.LiteLLMClient, "acompletion", answer)


def _usage_of(stream: bool) -> Any:
    model = LiteLlm(model="openai/x", llm_client=MeteredLiteLLMClient())
    request = LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text="hello")])])

    async def run() -> Any:
        responses = [r async for r in model.generate_content_async(request, stream=stream)]
        return [r.usage_metadata for r in responses if r.usage_metadata is not None][-1]

    return asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_a_nested_cache_write_reaches_the_usage(provider: None, stream: bool):
    usage = _usage_of(stream)

    assert usage.cached_content_token_count == 600
    assert getattr(usage, "cache_creation_input_tokens", None) == 300
