"""The turn's cache line per model: what each model's calls read and wrote from the cache."""

import asyncio
import logging
from types import SimpleNamespace

from google.adk.events import Event
from google.genai import types

from harness import wire_names
from harness.plugins.timing import TurnTimingPlugin


def _answer(model: str, prompt: int, cached: int, written: int = 0) -> Event:
    metadata = {wire_names.CACHE_WRITE_TOKENS: written} if written else None
    return Event(
        invocation_id="run-1",
        author="agent",
        model_version=model,
        custom_metadata=metadata,
        usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=prompt, cached_content_token_count=cached),
    )


def test_each_model_gets_its_hit_rate_and_writes(caplog):
    plugin = TurnTimingPlugin(clock=lambda: 0.0)
    context = SimpleNamespace(invocation_id="run-1")

    async def turn():
        await plugin.before_run_callback(invocation_context=context)
        for event in (_answer("haiku", 10_000, 0, 9_990), _answer("haiku", 10_200, 9_990, 200), _answer("gpt", 8_000, 7_600)):
            await plugin.on_event_callback(invocation_context=context, event=event)
        await plugin.after_run_callback(invocation_context=context)

    with caplog.at_level(logging.INFO, logger="harness.plugins.timing"):
        asyncio.run(turn())

    lines = [record.getMessage() for record in caplog.records if record.getMessage().startswith("turn cache:")]
    assert lines == [
        "turn cache: model=haiku calls=2 prompt_tokens=20200 cached_tokens=9990 written_tokens=10190 hit=0.495",
        "turn cache: model=gpt calls=1 prompt_tokens=8000 cached_tokens=7600 written_tokens=0 hit=0.950",
    ]
