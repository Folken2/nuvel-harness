"""The gateway's callbacks: a ``call_tool`` answer turned into the real tool's call
(tools/gateway/dispatch.py), and a call to a deferred tool that isn't loaded answered
(tools/gateway/not_loaded.py).

Both come before the approval gate: the gate sees the real tool, and a call that can't
run is never put to the person. The answer is rewritten in place and the callback
returns None: ADK stops at the first plugin that returns a response, and the plugins
after this one (the ledger's among them) must still see it.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from ..tools.gateway.deferred import DeferredTools
from ..tools.gateway.dispatch import from_dispatch
from ..tools.gateway.not_loaded import not_loaded_answer


class ToolGatewayPlugin(BasePlugin):
    def __init__(self, deferred: DeferredTools, forget: Callable[[str], None]) -> None:
        super().__init__(name="tool_gateway")
        self._deferred = deferred
        # Drops what the gateway kept for a run once it ends or pauses.
        self._forget = forget

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        held = self._deferred.of(callback_context.invocation_id)
        real = from_dispatch(llm_response.content, held.keys()) if held else None
        if real is not None:
            llm_response.content = real
        return None

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        return not_loaded_answer(self._deferred, tool, tool_context)

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._forget(invocation_context.invocation_id)
