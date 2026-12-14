"""Shows the model what its run has used of its limits (runs/run_meter.py): the callback only.

Before each model call it reads the run's standing from ``RunLimits`` and puts the meter
at the end of the request, after the latest tool results. Nothing is written to the
session and nothing is kept between calls.

Place it right after ``PrefixWatchPlugin``, the one plugin that may follow it: the meter
lies past the request's cache point and is never sent again, so the watch should compare
requests without it. It must come after ``RunLimits`` and every plugin that adds to the
request's messages (``ProgressReminderPlugin`` included), so it stays the last message.
It returns nothing.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

from .. import wire_names
from ..runs.run_meter import MeterSettings, meter_line, with_meter
from .limits import RunLimits


def _tools_off(llm_request: LlmRequest) -> bool:
    config = llm_request.config
    calling = config.tool_config.function_calling_config if config and config.tool_config else None
    return calling is not None and calling.mode == types.FunctionCallingConfigMode.NONE


class RunMeterPlugin(BasePlugin):
    """Puts the run meter last in each request that follows tool results.

    ``limits`` is the app's ``RunLimits``, whose counts it reads. ``clock`` must be the
    clock ``RunLimits`` starts runs on (``time.monotonic``); it is a parameter for tests.
    """

    def __init__(
        self,
        limits: RunLimits,
        settings: MeterSettings = MeterSettings(),
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(name="run_meter")
        self._limits = limits
        self._settings = settings
        self._clock = clock

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        if callback_context.state.get(wire_names.TASK_MARK) and not self._settings.in_tasks:
            return None
        # The run's last call (RunLimits turned tools off): nothing is left to plan.
        if _tools_off(llm_request):
            return None
        budget, ceiling = self._limits.standing(callback_context.invocation_id, callback_context.state)
        line = meter_line(budget, ceiling, self._clock(), self._settings)
        if line is not None:
            llm_request.contents = with_meter(llm_request.contents, line)
        return None
