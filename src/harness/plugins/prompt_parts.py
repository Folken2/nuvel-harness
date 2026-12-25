"""Measures what each model call's prompt is made of, for the ledger (context/prompt_parts.py).

The sizes go on the run's ledger state, and the call's settlement writes them in its
``details`` as ``prompt_parts``. It only reads the request, so its place is after every
plugin that changes one. With no ledger on the run it does nothing.
"""

from __future__ import annotations

from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin

from ..context.prompt_parts import measure, summary_texts
from ..ledger.context import current_run_ledger


class PromptPartsPlugin(BasePlugin):
    def __init__(self) -> None:
        super().__init__(name="prompt_parts")

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        run = current_run_ledger()
        if run is not None:
            run.prompt_parts = measure(llm_request, summary_texts(callback_context.session.events)).as_details()
        return None
