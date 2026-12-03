"""Makes the call a background task handed back, as the parent run's next step.

What is handed back and how it reads is runs/hand_back.py; which task has one waiting is
the board's (runs/tasks.py). This plugin only asks, before each of the parent's model
calls, and when a call is waiting answers in the model's place with that call. ADK then
runs it as any other: the approval gate asks the person (approval/gate.py, with
``hand_back`` on), and their yes runs it once.

After ``SteeringPlugin``: the task's report goes into the history first, so the model
reads why the call came before it reads the call's answer. And after anything that may
refuse the model call (the run limits), so a refused step doesn't use the call up.
"""

from __future__ import annotations

from typing import Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin

from .. import wire_names
from ..runs.hand_back import raised_call
from ..runs.run_scope import current_run_scope


class HandBackPlugin(BasePlugin):
    def __init__(self) -> None:
        super().__init__(name="hand_back")

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        if callback_context.state.get(wire_names.TASK_MARK):
            return None
        scope = current_run_scope()
        if scope is None:
            return None
        handed = scope.tasks.take_handed_back(scope.key, lambda tool: tool in llm_request.tools_dict)
        if handed is None:
            return None
        return LlmResponse(content=raised_call(handed))
