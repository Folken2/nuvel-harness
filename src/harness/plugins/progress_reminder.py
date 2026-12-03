"""Reminds the model to tell the person what it's doing after silent tool steps
(context/progress_reminder.py): the callback only.

Before each model call the request's messages get the reminders back in their places.
Nothing is kept between calls and nothing is written to the session. After every plugin
that rewrites or adds to the request's messages (``SteeringPlugin``, ``OldResultsPlugin``,
``ContextBudgetPlugin``), so it counts what the model will see; before ``PrefixWatchPlugin``.
"""

from __future__ import annotations

from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin

from .. import wire_names
from ..context.progress_reminder import ReminderSettings, with_reminders


class ProgressReminderPlugin(BasePlugin):
    def __init__(self, settings: ReminderSettings = ReminderSettings()) -> None:
        super().__init__(name="progress_reminder")
        self._settings = settings

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        # A background task has nobody watching (its mark is on its session's state).
        if callback_context.state.get(wire_names.TASK_MARK) and not self._settings.in_tasks:
            return None
        llm_request.contents = with_reminders(llm_request.contents, self._settings)
        return None
