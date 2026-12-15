"""Advisor checkpoints on heavy turns (``checkpoints/``): the callbacks only.

On a turn the host's predicate calls heavy, the harness consults the advisor itself,
once at each point, and the agent still does the work:

- **plan**, after the tool step that makes the turn heavy: the guidance is added to that
  tool's result, in place, so every plugin after this one sees the result it stands as;
- **review**, at the first call to a deliverable tool: the call is held and doesn't run,
  and the review is its result, so the agent fixes the deliverable and calls again;
- **review**, when there was no deliverable, at the answer: the reply gets a note
  (``replies/agent_note.py``) with the review, and the loop goes on for the corrections.
  The answer has already streamed to the person by then; the note says so.

A light turn costs nothing more: the predicate is false and nothing is called or changed.
A turn with no advisor, a spent budget or an advisor that can't be reached or fails goes
on as it would have. What a run has passed is read from its events, so a resumed run
doesn't consult twice; a set in memory covers the calls of one step, whose results aren't
in the session yet.

After ``BadRepliesPlugin``, which answers the review's note (and refuses a cut reply's
calls before this one holds any), and after ``LoopGuardPlugin``. Before
``ApprovalPlugin``: a held call is never put to the person or recorded as run. Before
``ToolResultLimitPlugin``, which then holds the result with the plan's guidance at its
end, the part it keeps. Given ``RunLimits``, each consultation's cost counts towards the
run's ceiling, as a consultation the agent asks for does.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from .. import wire_names
from ..call_memory import RUNS_KEPT
from ..checkpoints import wording
from ..checkpoints.consultation import as_text, consult, guidance_of, within
from ..checkpoints.marks import (
    CHECKPOINT_KEY,
    HELD_STATUS,
    REVIEW_NOTE_KIND,
    is_marked,
    mark,
    points_passed,
)
from ..checkpoints.points import Checkpoint, CheckpointSettings
from ..checkpoints.turn import IsHeavy, turn_so_far
from ..replies import agent_note
from ..tools.consult import AdvisorToolset
from .limits import RunLimits

logger = logging.getLogger(__name__)


class CheckpointPlugin(BasePlugin):
    def __init__(
        self,
        advisor: AdvisorToolset,
        settings: CheckpointSettings,
        is_heavy: IsHeavy,
        limits: Optional[RunLimits] = None,
    ) -> None:
        super().__init__(name="advisor_checkpoints")
        self._advisor = advisor
        self._settings = settings
        self._is_heavy = is_heavy
        self._limits = limits
        self._started: OrderedDict[str, set[Checkpoint]] = OrderedDict()

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        if not isinstance(result, dict) or is_marked(result) or tool.name == agent_note.NOTE_CALL:
            return None
        if not self._due(tool_context, Checkpoint.PLAN):
            return None
        material = wording.PLAN_MATERIAL.format(
            tool=tool.name, material=within(as_text(result), self._settings.context_chars)
        )
        guidance = await self._consult(
            tool_context,
            Checkpoint.PLAN,
            self._trigger(tool_context),
            self._settings.plan_brief,
            material,
        )
        if guidance is not None:
            result[CHECKPOINT_KEY] = mark(Checkpoint.PLAN, guidance, wording.PLAN_INSTRUCTION)
        return None

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        if tool.name not in self._settings.deliverables or not self._due(
            tool_context, Checkpoint.REVIEW
        ):
            return None
        material = as_text({"tool": tool.name, "arguments": tool_args})
        guidance = await self._review(tool_context, self._trigger(tool_context), material)
        if guidance is None:
            return None
        instruction = wording.HELD_INSTRUCTION.format(tool=tool.name)
        return {
            "status": HELD_STATUS,
            CHECKPOINT_KEY: mark(Checkpoint.REVIEW, guidance, instruction),
        }

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        answer = _answer(llm_response)
        if answer is None or not self._due(callback_context, Checkpoint.REVIEW):
            return None
        guidance = await self._review(callback_context, callback_context.invocation_id, answer)
        if guidance is not None:
            note = wording.ANSWER_NOTE.format(
                guidance=guidance, instruction=wording.ANSWER_INSTRUCTION
            )
            agent_note.add_note(llm_response, REVIEW_NOTE_KIND, note)
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._started.pop(invocation_context.invocation_id, None)

    def _due(self, context: ToolContext, point: Checkpoint) -> bool:
        """Whether ``point`` is to be consulted now; if so, it is marked started.

        Marked before anything is awaited, so the other calls of the same step, run side
        by side, see it."""
        if point not in self._settings.points:
            return False
        started = self._started.get(context.invocation_id, set())
        if (
            point in started
            or not self._is_heavy(turn_so_far(context))
            or point in points_passed(context)
        ):
            return False
        self._started[context.invocation_id] = {*started, point}
        self._started.move_to_end(context.invocation_id)
        while len(self._started) > RUNS_KEPT:
            self._started.popitem(last=False)
        return True

    async def _review(self, context: ToolContext, trigger: str, material: str) -> Optional[str]:
        question = wording.REVIEW_QUESTION.format(checklist=self._settings.review_checklist)
        material = wording.REVIEW_MATERIAL.format(
            material=within(material, self._settings.context_chars)
        )
        return await self._consult(context, Checkpoint.REVIEW, trigger, question, material)

    async def _consult(
        self, context: ToolContext, point: Checkpoint, trigger: str, question: str, material: str
    ) -> Optional[str]:
        consulted = await consult(self._advisor, context, point, trigger, question, material)
        if consulted is None:
            logger.info("advisor checkpoint %s skipped: no advisor or no budget left", point.value)
            return None
        tool, result = consulted
        if self._limits is not None:
            budget = self._limits.budget(context.invocation_id)
            budget.cost_usd += self._limits.costs.cost_of_tool(tool.name, result)
        guidance = guidance_of(result)
        logger.info(
            "advisor checkpoint %s: %s",
            point.value,
            "consulted" if guidance else result.get("status"),
        )
        return guidance

    @staticmethod
    def _trigger(context: ToolContext) -> str:
        return context.function_call_id or context.invocation_id


def _answer(response: LlmResponse) -> Optional[str]:
    """The text of a reply that ends the turn: whole, with no call and no error."""
    if not _ends_turn(response) or response.content is None:
        return None
    text = "".join(part.text or "" for part in response.content.parts or [] if not part.thought)
    return text if text.strip() else None


def _ends_turn(response: LlmResponse) -> bool:
    """A whole reply with no tool call, no error, and not the last call of a paused run."""
    if response.partial or response.error_code:
        return False
    if wire_names.PAUSED in (response.custom_metadata or {}):
        return False
    parts = (response.content.parts if response.content else None) or []
    return not any(part.function_call is not None for part in parts)
