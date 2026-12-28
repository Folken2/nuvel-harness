"""Gives what a tool found a number the answer cites with, and tells the client.

After each call the product's extractors (sources/extractors.py) read the result. Each
source gets its conversation-wide number (sources/numbers.py), the numbers go at the
start of the result for the model (sources/stamp.py), and the records go on the call's
event under ``wire_names.SOURCES``, keyed by call id. On a final answer it checks the
markers (sources/markers.py) and puts the numbers used and made up under
``wire_names.CITATIONS``. It changes the result and the events in place and returns
nothing, so it may stand anywhere before ``ToolResultLimitPlugin``. ADK callbacks only.

The person's message is read too, by the product's message extractors: the files it brings
are numbered the same way, their numbers go in one more text part at the message's end,
and the records go on the run's first event under ``wire_names.MESSAGE_SOURCES``. That
event also saves the new numbers (its state delta), and ADK appends it before any tool of
the run starts, so a tool's sources number on from the message's.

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
from google.genai import types

from .. import wire_names
from ..sources.extractors import Extractor, MessageExtractor, ToolCall, extract, extract_message
from ..sources.markers import check_markers
from ..sources.numbers import number, saved_keys
from ..sources.stamp import CITE_KEY, stamp_message, stamp_result

logger = logging.getLogger(__name__)


class _MessageSources:
    """What a message's files got, held until the run's first event carries it."""

    def __init__(self, records: list[dict[str, Any]], keys: Optional[list[str]]) -> None:
        self.records = records
        self.keys = keys


class SourcesPlugin(BasePlugin):
    def __init__(self, extractors: Sequence[Extractor], message_extractors: Sequence[MessageExtractor] = ()) -> None:
        super().__init__(name="sources")
        self._extractors = tuple(extractors)
        self._message_extractors = tuple(message_extractors)
        self._found: dict[str, dict[str, list[dict[str, Any]]]] = {}
        self._from_message: dict[str, _MessageSources] = {}

    async def on_user_message_callback(
        self, *, invocation_context: InvocationContext, user_message: types.Content
    ) -> Optional[types.Content]:
        if not self._message_extractors:
            return None
        drafts = extract_message(self._message_extractors, user_message)
        if not drafts:
            return None
        try:
            # Numbered on a copy: the run's first event saves the keys (see the docstring).
            known = saved_keys(invocation_context.session.state)
            scratch: dict[str, Any] = {wire_names.SOURCE_KEYS: list(known)}
            sources = number(scratch, drafts)
            stamp_message(user_message, sources)
        except Exception as error:  # noqa: BLE001 - a source never costs the turn
            logger.warning("sources of a message skipped: %s", type(error).__name__)
            return None
        keys = scratch[wire_names.SOURCE_KEYS]
        self._from_message[invocation_context.invocation_id] = _MessageSources(
            records=[source.as_wire() for source in sources],
            keys=keys if len(keys) != len(known) else None,
        )
        # In place: a returned message would end the chain here.
        return None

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
        self._send_message_sources(invocation_context, event)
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

    def _send_message_sources(self, invocation_context: InvocationContext, event: Event) -> None:
        held = self._from_message.pop(invocation_context.invocation_id, None)
        if held is None:
            return
        event.custom_metadata = {**(event.custom_metadata or {}), wire_names.MESSAGE_SOURCES: held.records}
        if held.keys is not None:
            event.actions.state_delta[wire_names.SOURCE_KEYS] = held.keys

    def _check_answer(self, invocation_context: InvocationContext, event: Event) -> None:
        parts = event.content.parts if event.content and event.content.parts else []
        text = "".join(part.text for part in parts if part.text and not part.thought)
        # An answer that is the run's first event saves the message's numbers itself.
        keys = event.actions.state_delta.get(wire_names.SOURCE_KEYS)
        known = len(keys) if isinstance(keys, list) else len(saved_keys(invocation_context.session.state))
        check = check_markers(text, known=known)
        if not check.used and not check.invented:
            return
        if check.invented:
            logger.info("answer cited %d source numbers that don't exist", len(check.invented))
        citations = {"used": check.used, "invented": check.invented}
        event.custom_metadata = {**(event.custom_metadata or {}), wire_names.CITATIONS: citations}

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._found.pop(invocation_context.invocation_id, None)
        self._from_message.pop(invocation_context.invocation_id, None)

    async def on_run_error_callback(self, *, invocation_context: InvocationContext, error: Exception) -> None:
        # A run that fails skips after_run_callback.
        self._found.pop(invocation_context.invocation_id, None)
        self._from_message.pop(invocation_context.invocation_id, None)
