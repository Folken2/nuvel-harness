"""Gives what a tool found a number the answer cites with, and tells the client.

After each call the product's extractors (sources/extractors.py) read the result. Each
source gets its conversation-wide number (sources/numbers.py), the numbers go at the
start of the result for the model (sources/stamp.py), and the records go on the call's
event under ``wire_names.SOURCES``, keyed by call id. On a final answer it checks the
markers (sources/markers.py) and puts the numbers used and made up under
``wire_names.CITATIONS``. It changes the result and the events in place and returns
nothing, so it may stand anywhere before ``ToolResultLimitPlugin``. ADK callbacks only.

Parallel calls share the session's state, so each numbers on from the others' writes;
ADK saves the last write of the list when it merges their events.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from .. import wire_names
from ..sources.extractors import Extractor, ToolCall, extract
from ..sources.markers import check_markers
from ..sources.numbers import number, saved_keys
from ..sources.stamp import CITE_KEY, stamp_result

logger = logging.getLogger(__name__)


class SourcesPlugin(BasePlugin):
    def __init__(self, extractors: Sequence[Extractor]) -> None:
        super().__init__(name="sources")
        self._extractors = tuple(extractors)
        self._found: dict[str, dict[str, list[dict[str, Any]]]] = {}

    async def after_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext, result: Any
    ) -> Optional[dict]:
        if not isinstance(result, dict):
            return None
        drafts = extract(self._extractors, ToolCall(name=tool.name, args=tool_args, result=result))
        if not drafts:
            return None
        try:
            sources = number(tool_context.state, drafts)
            stamped = stamp_result(result, sources)
        except Exception as error:  # noqa: BLE001 - a source never costs the call
            logger.warning("sources of %s skipped: %s", tool.name, type(error).__name__)
            return None
        if not stamped:
            logger.info("%s has its own %r: its sources go to the client only", tool.name, CITE_KEY)
        if tool_context.function_call_id:
            calls = self._found.setdefault(tool_context.invocation_id, {})
            calls[tool_context.function_call_id] = [source.as_wire() for source in sources]
        # In place: a returned result would end the chain here.
        return None

    async def on_event_callback(self, *, invocation_context: InvocationContext, event: Event) -> Optional[Event]:
        if event.partial:
            return None
        responses = event.get_function_responses()
        if responses:
            self._send_sources(invocation_context, event, {response.id for response in responses if response.id})
        elif event.is_final_response():
            self._check_answer(invocation_context, event)
        # In place, returning nothing: a returned event would end the chain here.
        return None

    def _send_sources(self, invocation_context: InvocationContext, event: Event, ids: set[str]) -> None:
        found = self._found.get(invocation_context.invocation_id)
        if not found:
            return
        sources = {call_id: found.pop(call_id) for call_id in list(found) if call_id in ids}
        if not found:
            del self._found[invocation_context.invocation_id]
        if not sources:
            return
        event.custom_metadata = {**(event.custom_metadata or {}), wire_names.SOURCES: sources}

    def _check_answer(self, invocation_context: InvocationContext, event: Event) -> None:
        parts = event.content.parts if event.content and event.content.parts else []
        text = "".join(part.text for part in parts if part.text and not part.thought)
        check = check_markers(text, known=len(saved_keys(invocation_context.session.state)))
        if not check.used and not check.invented:
            return
        if check.invented:
            logger.info("answer cited %d source numbers that don't exist", len(check.invented))
        citations = {"used": check.used, "invented": check.invented}
        event.custom_metadata = {**(event.custom_metadata or {}), wire_names.CITATIONS: citations}

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._found.pop(invocation_context.invocation_id, None)

    async def on_run_error_callback(self, *, invocation_context: InvocationContext, error: Exception) -> None:
        # A run that fails skips after_run_callback.
        self._found.pop(invocation_context.invocation_id, None)
