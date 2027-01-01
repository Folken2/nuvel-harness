"""The model's bad replies: the callbacks only, logic in ``replies/``.

After each reply, in place, returning nothing, so the ledger, the cache count and the
logs after this plugin see the reply that stands:

- its tool calls' arguments are repaired where the schema leaves no doubt, and each
  repair is logged (``replies/argument_repair.py``);
- a reply cut at the output limit keeps its text, and its calls are held: each is
  answered with a refusal before any other tool callback sees it, so none runs, none is
  asked about and none is recorded as run (``replies/cut_reply.py``). When ADK dropped
  the cut call for its broken arguments, the reply gets a note instead, once per run,
  and a stream's text sent ahead of the dropped call stands, not an error;
- a reply with a call whose arguments aren't JSON gets a note, twice running at most
  (``replies/malformed_call.py``);
- an empty reply gets a note (``replies/empty_reply.py``), and so does a tool call written
  out as text, which loses its markup (``replies/written_call.py``): a few times in a run
  at most.

Each of these replies but a repaired one carries what was wrong with it on its metadata
(``wire_names.BAD_REPLY``), which the ledger keeps, so how often it happens can be counted.

A note is a call of the agent's own that this plugin answers, so the loop goes on; before
each model call the request is rewritten so the provider sees the note as user text and
never that call (``replies/agent_note.py``).

What the reply's callback needs of the request (its tools, and whether the stream has
written a call) is kept in memory, never in session state (``call_memory.py``): state
written before a model call is sent again with every chunk of its reply.

Right after ``PlanFieldPlugin``: its before-model callback adds the plan field to the
declarations whose schemas this one keeps, and its after-model callback lifts the field
into todo_list calls, which a cut reply's refusal then covers too. Before the approval
plugin, the first other before-tool callback that returns a value.
"""

from __future__ import annotations

import logging
import weakref
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from .. import run_state, wire_names
from ..call_memory import CallMemory
from ..replies import agent_note, cut_reply, empty_reply, malformed_call, written_call
from ..replies.argument_repair import declared_schema, repair_arguments

logger = logging.getLogger(__name__)

_NOTES = {
    empty_reply.KIND: empty_reply.NOTE,
    cut_reply.DROPPED_KIND: cut_reply.DROPPED_NOTE,
    malformed_call.KIND: malformed_call.NOTE,
    written_call.KIND: written_call.NOTE,
}

# What a reply cut at the output limit with its calls whole enough to hold is marked with;
# the other kinds are their notes'.
_CUT = "cut_call"
# How often running the model is asked again for a call whose arguments were broken.
_MALFORMED_ASKS = 2


@dataclass
class _Call:
    """The model call going on: its request, for the tools it declared (a schema is read
    from them only for a call the reply makes), and whether its stream has written a
    tool call, so one that ends cut at the output limit with no call in it is read as a
    dropped call (``replies/cut_reply.py``).

    The request is held weakly. ADK keeps it for as long as the call's replies are
    coming, which is as long as it is read here; a call that never ends (a run that was
    stopped) then leaves no request and none of its declarations behind in memory."""

    request: weakref.ref[LlmRequest]
    streamed_call: bool = False

    @property
    def tools(self) -> list[Any]:
        request = self.request()
        config = request.config if request is not None else None
        return list(config.tools) if config is not None and config.tools else []


class BadRepliesPlugin(BasePlugin):
    """``notes`` are further kinds of note this plugin answers, by kind: another plugin
    adds the note call to a reply, and the text it stands for is given here. A note
    written for its one reply is answered with its text, which ``add_note`` keeps by the
    id of the call it made; a call the model wrote under the note's name gets the fixed
    note of its kind, never text of its own.

    ``asks`` is how often in one run the model is asked again after an empty reply, and
    after a call written as text; past it, that reply ends the turn."""

    def __init__(self, notes: Optional[Mapping[str, str]] = None, asks: int = 3) -> None:
        super().__init__(name="bad_replies")
        self._asks = asks
        self._notes = {**(notes or {}), **_NOTES}
        self._calls: CallMemory[_Call] = CallMemory()

    async def before_model_callback(
        self, *, callback_context: CallbackContext, llm_request: LlmRequest
    ) -> Optional[LlmResponse]:
        llm_request.contents = agent_note.as_sent(llm_request.contents)
        self._calls.keep(callback_context, _Call(weakref.ref(llm_request)))
        return None

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        # A partial response's calls never run; the final one carries them all. One that
        # writes a call is remembered: a stream that drops it ends with no call in it.
        if wire_names.ANSWER_RESTARTED in (llm_response.custom_metadata or {}):
            # What the stream wrote until now is void, a call included.
            if (going := self._calls.of(callback_context)) is not None:
                going.streamed_call = False
        if llm_response.partial:
            if cut_reply.writes_call(llm_response):
                going = self._calls.of(callback_context)
                if going is not None:
                    going.streamed_call = True
            return None
        going = self._calls.of(callback_context)
        call_streamed = going is not None and going.streamed_call
        last_call = wire_names.PAUSED in (llm_response.custom_metadata or {})
        self._repair(going.tools if going is not None else [], llm_response)
        calls = cut_reply.cut_calls(llm_response)
        if calls:
            _mark(llm_response, _CUT)
            held = cut_reply.held_ids(calls)
            callback_context.state[run_state.CUT_CALLS] = [
                *(callback_context.state.get(run_state.CUT_CALLS) or []),
                *held,
            ]
            cut_reply.clear_limit_error(llm_response)
            logger.warning(
                "reply cut at the output limit: %d tool call(s) not run (%s)",
                len(held),
                ", ".join(call.name or "?" for call in calls),
            )
        elif cut_reply.text_before_dropped_call(llm_response, call_streamed):
            # The turn goes on past it, so its limit is not the error that ends the turn.
            # Cleared even when this run already sent its note: then the dropped call that
            # follows keeps its own limit error, the turn ends there, and the text stands
            # as the answer so far instead of the turn failing twice.
            cut_reply.clear_limit_error(llm_response)
            _mark(llm_response, cut_reply.DROPPED_KIND)
        elif cut_reply.dropped_call(llm_response, call_streamed):
            _mark(llm_response, cut_reply.DROPPED_KIND)
            if self._may_ask(callback_context, cut_reply.DROPPED_KIND, 1):
                cut_reply.clear_limit_error(llm_response)
                agent_note.add_note(llm_response, cut_reply.DROPPED_KIND)
                logger.warning("reply cut at the output limit, its call dropped: the model is told once")
        elif malformed_call.is_malformed(llm_response):
            _mark(llm_response, malformed_call.KIND)
            if last_call:
                # No tool may run any more, so a call that couldn't is no error either.
                malformed_call.clear_error(llm_response)
            elif self._may_ask(callback_context, malformed_call.KIND, _MALFORMED_ASKS):
                malformed_call.drop_calls(llm_response)
                malformed_call.clear_error(llm_response)
                agent_note.add_note(llm_response, malformed_call.KIND)
                logger.warning("a tool call's arguments are not JSON: the model is asked for it again")
        elif not last_call and malformed_call.text_before(llm_response, call_streamed):
            # Its stream's usage comes with this text, so the ledger settles the call here.
            _mark(llm_response, malformed_call.KIND)
            malformed_call.drop_reasoning_alone(llm_response)
        elif empty_reply.is_empty(llm_response):
            _mark(llm_response, empty_reply.KIND)
            if self._may_ask(callback_context, empty_reply.KIND, self._asks):
                agent_note.add_note(llm_response, empty_reply.KIND)
                logger.warning("empty reply: the model is asked again")
        elif written_call.take_out(llm_response):
            _mark(llm_response, written_call.KIND)
            if self._may_ask(callback_context, written_call.KIND, self._asks):
                agent_note.add_note(llm_response, written_call.KIND)
                logger.warning("a tool call written as text: the model is asked for the call again")
        else:
            self._sound(callback_context)
        return None

    @staticmethod
    def _may_ask(callback_context: CallbackContext, kind: str, most: int) -> bool:
        """Whether this run has sent fewer than ``most`` notes of ``kind``; counts this one."""
        sent = list(callback_context.state.get(run_state.NOTES_SENT) or [])
        if sent.count(kind) >= most:
            return False
        callback_context.state[run_state.NOTES_SENT] = [*sent, kind]
        return True

    @staticmethod
    def _sound(callback_context: CallbackContext) -> None:
        """A reply with nothing wrong: broken calls are counted from here again, so one now
        and then in a long run never ends it."""
        sent = list(callback_context.state.get(run_state.NOTES_SENT) or [])
        if malformed_call.KIND in sent:
            callback_context.state[run_state.NOTES_SENT] = [kind for kind in sent if kind != malformed_call.KIND]

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        if tool.name == agent_note.NOTE_CALL:
            written = agent_note.written_note(tool_context.function_call_id)
            if written is not None:
                return agent_note.note_result(written)
            return agent_note.note_result(self._notes.get(str(tool_args.get("kind")), empty_reply.NOTE))
        if tool_context.function_call_id in (tool_context.state.get(run_state.CUT_CALLS) or []):
            return cut_reply.refusal(tool.name)
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._calls.forget(invocation_context.invocation_id)

    @staticmethod
    def _repair(tools: list[Any], llm_response: LlmResponse) -> None:
        declared = [tool for tool in tools if isinstance(tool, types.Tool)]
        for part in (llm_response.content.parts if llm_response.content else None) or []:
            call = part.function_call
            if not call or not call.name or not isinstance(call.args, dict):
                continue
            schema = declared_schema(declared, call.name)
            if schema is None:
                continue
            repaired, repairs = repair_arguments(call.args, schema)
            if repairs:
                call.args = repaired
                # Where and what, never the values: they can be the person's data.
                logger.info("repaired %s arguments: %s", call.name, "; ".join(map(str, repairs)))


def _mark(llm_response: LlmResponse, kind: str) -> None:
    llm_response.custom_metadata = {**(llm_response.custom_metadata or {}), wire_names.BAD_REPLY: kind}
