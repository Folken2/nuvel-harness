"""Sends older tool results as previews once the prompt nears its limit (context/old_results.py).

Before each model call: when the run's last prompt reached the trigger and a batch of
older results is worth masking, the mark moves and each result of the batch is saved
whole as a file of the conversation. Then every result up to the mark goes out as its
preview and a note naming that file, at this call and at every later one. Only the
request changes: the session keeps each result as the tool returned it.

A batch whose results can't all be saved isn't masked: nothing the model can't read
back is taken out of a conversation that keeps files. A run that keeps none (a
background task) is masked with a note that says so.

While the session has no mark and the prompt is under the trigger, nothing can be masked,
and no result is read: most model calls of most runs.

The size history is rolled up at is the run's own (``plugins/context_budget.py``), read
from the invocation; ``fallback_threshold`` stands in when compaction is off.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Collection
from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin

from ..context.old_results import (
    MARK_KEY,
    MaskSettings,
    Result,
    due,
    masked,
    next_mark,
    results_of,
    to_mask,
)
from ..context.tool_results import result_text as readable_result_text
from ..files.conversation_files import keeps_files
from ..files.tool_result_copy import keep_masked, masked_copy_name

logger = logging.getLogger(__name__)


def _opening(result: Result) -> str:
    return f"[Earlier tool result shortened (it was {result.chars:,} characters); start shown."


def _saved_text(result: Result) -> str:
    """Readable text for MCP envelopes, canonical JSON for everything else."""
    response = result.response
    if isinstance(response, dict) and isinstance(response.get("content"), list):
        return readable_result_text(response)
    return result.text


class OldResultsPlugin(BasePlugin):
    """``reader`` is the tool that reads a saved copy a chunk at a time; its own results
    are masked without a copy, since the file they read is still there. ``never`` names
    tools whose results always stay whole."""

    def __init__(
        self,
        settings: MaskSettings,
        reader: str,
        fallback_threshold: int,
        never: Collection[str] = (),
    ) -> None:
        super().__init__(name="old_results")
        self._settings = settings
        self._reader = reader
        self._fallback_threshold = fallback_threshold
        self._never = frozenset(never)

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        state = callback_context.state
        mark = state.get(MARK_KEY)
        prompt_tokens = self._last_prompt_tokens(callback_context)
        threshold = self._threshold(callback_context)
        is_due = due(prompt_tokens, threshold, self._settings)
        if mark is None and not is_due:
            return None
        results = results_of(llm_request.contents, self._never, stop_at=None if is_due else mark)
        if not results:
            return None
        keeps = keeps_files(state)
        moved = next_mark(results, mark, prompt_tokens, threshold, self._settings) if is_due else None
        if moved is not None:
            batch = to_mask(results, moved, after=mark)
            if not keeps or await self._all_saved(callback_context, batch):
                state[MARK_KEY] = mark = moved
                logger.info(
                    "run %s: masked %d older tool results, about %s tokens",
                    callback_context.invocation_id,
                    len(batch),
                    f"{sum(result.saving for result in batch):,}",
                )
        going = to_mask(results, mark)
        if going:
            # A method, the same at every call: a result's preview is then made once.
            note = self._note_of_saved if keeps else self._note_of_unsaved
            llm_request.contents = masked(llm_request.contents, going, note)
        return None

    async def _all_saved(self, context: CallbackContext, batch: list[Result]) -> bool:
        pending = [result for result in batch if result.name != self._reader]
        if not pending:
            return True
        saved = await asyncio.gather(
            *(keep_masked(context, result.name, result.key, _saved_text(result)) for result in pending)
        )
        return all(name is not None for name in saved)

    def _note(self, result: Result, keeps: bool) -> str:
        if result.name == self._reader:
            return f"{_opening(result)} Read the saved file again with {self._reader} if needed.]"
        if keeps:
            name = masked_copy_name(result.name, result.key)
            return (
                f"{_opening(result)} Full text saved as {name!r} — call {self._reader} "
                "(start=0 or query) instead of re-running the tool.]"
            )
        return (
            f"{_opening(result)} The rest wasn't kept. Work from the preview, or re-run only "
            "if the tool is read-only.]"
        )

    def _note_of_saved(self, result: Result) -> str:
        """The note in a conversation that keeps files: it names the saved copy."""
        return self._note(result, keeps=True)

    def _note_of_unsaved(self, result: Result) -> str:
        """The note in a run that keeps no files: the rest is gone."""
        return self._note(result, keeps=False)

    def _threshold(self, context: CallbackContext) -> int:
        config = context.get_invocation_context().events_compaction_config
        return (config.token_threshold if config else None) or self._fallback_threshold

    @staticmethod
    def _last_prompt_tokens(context: CallbackContext) -> Optional[int]:
        """What the session's last model call was sent, as the provider counted it. A
        summary's own call doesn't count: its prompt isn't the conversation's."""
        for event in reversed(context.session.events):
            usage = event.usage_metadata
            if event.partial or (event.actions and event.actions.compaction):
                continue
            if usage and usage.prompt_token_count:
                return usage.prompt_token_count
        return None
