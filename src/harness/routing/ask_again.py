"""ADK's LiteLLM model, with a reply that breaks off part-way asked for again.

``routing/client.py`` sends again only a request that failed before its answer began. Once
an answer is streaming, a dropped connection or a provider that fails used to end the run
with half a reply. ADK gathers a streamed reply inside one ``generate_content_async`` call,
so a second answer has to be a second call of it, which is what this model makes: the same
request, a new reply, nothing left over from the first.

What was already streamed can't be taken back, so the first response of the new reply says
so: ``wire_names.ANSWER_RESTARTED`` on its metadata means the partial responses since the
last whole one are void, and a client drops their text. It comes with the new reply's first
words and not before, so when no new reply ever comes, the half that did still stands.

Nothing runs twice. ADK runs a tool call only from a whole response, and once one was given
this model never asks again.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from typing import Any, Optional

from google.adk.models import LlmRequest, LlmResponse
from google.adk.models.lite_llm import LiteLlm

from .. import wire_names
from ..ledger import meter
from ..runs.retry_window import current_window, wait_left
from . import retry_policy

logger = logging.getLogger(__name__)


# Roughly, in most languages: only to charge a broken answer, whose usage never comes.
_CHARACTERS_PER_TOKEN = 4


def _length(response: LlmResponse) -> int:
    """The characters a response brought: words, thoughts and what it wrote of a call."""
    parts = (response.content.parts if response.content else None) or []
    calls = [part.function_call for part in parts if part.function_call]
    return sum(len(part.text or "") for part in parts) + sum(len(str(call.args or "")) for call in calls)


def _next_wait(error: Exception, asked_again: int, settings: retry_policy.Settings) -> Optional[float]:
    """The wait before asking again, or None when this break isn't worth it."""
    if asked_again >= settings.retries or not retry_policy.lifts_mid_answer(error):
        return None
    delay = retry_policy.server_delay(error)
    wait = retry_policy.backoff(asked_again, settings, random.random()) if delay is None else delay
    window = current_window()
    if window is not None and time.monotonic() >= window.deadline:
        return None
    return wait if wait <= wait_left(settings.max_wait, window) else None


class AskAgainLiteLlm(LiteLlm):
    """``ask_again`` is asked at each break: how many more times a reply that broke off is
    asked for, and the waits between. Its ``retries`` are per model call, and apart from the
    client's own, which are for a request that got no answer."""

    def __init__(self, model: str, *, ask_again: Callable[[], retry_policy.Settings], **kwargs: Any) -> None:
        super().__init__(model=model, **kwargs)
        self._ask_again = ask_again

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        asked_again = 0
        # Whether partial responses of a reply that broke off are out, not yet called void.
        void = False
        while True:
            said = whole = False
            written = 0
            try:
                async with aclosing(super().generate_content_async(llm_request, stream=stream)) as reply:
                    async for response in reply:
                        if void:
                            response.custom_metadata = {
                                **(response.custom_metadata or {}), wire_names.ANSWER_RESTARTED: True,
                            }
                            void = False
                        said = True
                        whole = whole or not response.partial
                        written += _length(response)
                        yield response
                return
            except Exception as error:
                # The client gave the request up itself: it has tried what there was to try.
                if not stream or whole or retry_policy.was_given_up(error):
                    raise
                # Settled here, last break included: its answer had begun, so it isn't free.
                meter.attempt_failed(error, written=max(1, written // _CHARACTERS_PER_TOKEN))
                wait = _next_wait(error, asked_again, self._ask_again())
                if wait is None:
                    raise
                # Never the provider's text in the log: it can carry the URL or a key.
                logger.warning(
                    "%s: the answer broke off (%s); asking again in %.1fs",
                    llm_request.model or self.model, type(error).__name__, wait,
                )
                call = meter.last_call()
            asked_again += 1
            void = void or said
            window = current_window()
            if window is not None:
                window.wait_left -= wait
            await asyncio.sleep(wait)
            meter.repeat_call(call)
