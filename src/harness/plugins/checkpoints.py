"""Advisor checkpoints on heavy turns (``checkpoints/``): the callbacks only.

On a turn the host's predicate calls heavy, the harness consults the advisor itself,
once at each point, and the agent still does the work:

- **plan**, after the tool step that makes the turn heavy, unless the review has come
  first: the guidance is added to that tool's result, in place, so every plugin after
  this one sees the result it stands as. A deliverable, the agent's own consultation and
  a result that isn't a dict never carry it;
- **review**, at the first call to a deliverable tool: the call is held and doesn't run,
  and the review is its result, so the agent fixes the deliverable and calls again.
  Other deliverable calls of the same step are held with the same review;
- **review**, when there was no deliverable, at the answer: the reply gets a note
  (``replies/agent_note.py``) with the review, and the loop goes on for the corrections.
  The answer has already streamed to the person by then; the note says so. A reply cut
  at the output limit is not an answer.

A light turn costs nothing more: the predicate is false and nothing is called or changed.
A turn with no advisor, a spent budget or an advisor that can't be reached or fails goes
on as it would have. Each point is tried once per run: a set in memory covers the run in
this process, and the run's record in session state (``checkpoints/marks.py``) a run a
restart resumes. Given ``RunLimits``, each consultation's cost counts towards the run's
ceiling, put back from the record when a run resumes.

After ``RunLimits`` (its before-run callback starts the budget this one adds to), after
``BadRepliesPlugin``, which answers the review's note and refuses a cut reply's calls
first, after ``LoopGuardPlugin``, and after a ledger plugin that settles each reply, so a
reply is settled before its review's call is made. Before ``ApprovalPlugin``: a held call
is never put to the person or recorded as run. Before ``ToolResultLimitPlugin``, which
then holds the result with the plan's guidance at its end, the part it keeps. A tool
ledger after this plugin times the tool with the plan's consultation in it.
"""

from __future__ import annotations

import asyncio
import logging
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.models import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from .. import wire_names
from ..call_memory import RUNS_KEPT
from ..checkpoints import wording
from ..checkpoints.consultation import as_text, consult, guidance_of, within
from ..checkpoints.marks import (
    CHECKPOINT_KEY,
    HELD_STATUS,
    REVIEW_NOTE_KIND,
    cost_recorded,
    is_marked,
    mark,
    points_passed,
    record,
)
from ..checkpoints.points import Checkpoint, CheckpointSettings
from ..checkpoints.turn import IsHeavy, run_events, turn_so_far
from ..replies import agent_note
from ..tools.consult import AdvisorConsultTool, AdvisorToolset
from .limits import RunLimits

logger = logging.getLogger(__name__)


@dataclass
class _Run:
    """One run's checkpoints in this process: the points started, and the review of a
    held deliverable with the step it was held in, for that step's other deliverables."""

    started: set[Checkpoint] = field(default_factory=set)
    review: Optional[asyncio.Future[Optional[str]]] = None
    review_step: Optional[str] = None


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
        self._runs: OrderedDict[str, _Run] = OrderedDict()

    async def before_run_callback(self, *, invocation_context: InvocationContext) -> None:
        if self._limits is None:
            return None
        spent = cost_recorded(CallbackContext(invocation_context))
        if spent:
            self._limits.budget(invocation_context.invocation_id).cost_usd += spent
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> Optional[dict[str, Any]]:
        if (
            not self._may_carry_plan(tool, result)
            or Checkpoint.REVIEW in self._run(tool_context).started
        ):
            return None
        if not self._due(tool_context, Checkpoint.PLAN):
            return None
        material = wording.PLAN_MATERIAL.format(
            tool=tool.name, material=within(as_text(result), self._settings.context_chars)
        )
        guidance = await self._consult(
            tool_context, Checkpoint.PLAN, self._settings.plan_brief, material
        )
        if guidance is not None:
            result[CHECKPOINT_KEY] = mark(Checkpoint.PLAN, guidance, wording.PLAN_INSTRUCTION)
        return None

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> Optional[dict[str, Any]]:
        if tool.name not in self._settings.deliverables:
            return None
        run = self._run(tool_context)
        step = _step_of(tool_context)
        if run.review is not None and step is not None and step == run.review_step:
            return _held(tool.name, await run.review)
        if not self._due(tool_context, Checkpoint.REVIEW):
            return None
        run.review, run.review_step = asyncio.get_running_loop().create_future(), step
        guidance: Optional[str] = None
        try:
            material = as_text({"tool": tool.name, "arguments": tool_args})
            guidance = await self._review(tool_context, material)
        finally:
            run.review.set_result(guidance)
        return _held(tool.name, guidance)

    async def after_model_callback(
        self, *, callback_context: CallbackContext, llm_response: LlmResponse
    ) -> Optional[LlmResponse]:
        answer = _answer(llm_response)
        if answer is None or not self._due(callback_context, Checkpoint.REVIEW):
            return None
        guidance = await self._review(callback_context, answer)
        if guidance is not None:
            note = wording.ANSWER_NOTE.format(
                guidance=guidance, instruction=wording.ANSWER_INSTRUCTION
            )
            agent_note.add_note(llm_response, REVIEW_NOTE_KIND, note)
        return None

    async def after_run_callback(self, *, invocation_context: InvocationContext) -> None:
        self._runs.pop(invocation_context.invocation_id, None)

    def _may_carry_plan(self, tool: BaseTool, result: Any) -> bool:
        """A result the plan's guidance can be added to: a dict of a tool that is neither
        a deliverable, nor the advisor itself, nor a note, nor already marked."""
        return (
            isinstance(result, dict)
            and not is_marked(result)
            and tool.name not in self._settings.deliverables
            and tool.name != agent_note.NOTE_CALL
            and not isinstance(tool, AdvisorConsultTool)
        )

    def _run(self, context: ToolContext) -> _Run:
        run = self._runs.get(context.invocation_id)
        if run is None:
            run = self._runs[context.invocation_id] = _Run()
            while len(self._runs) > RUNS_KEPT:
                self._runs.popitem(last=False)
        return run

    def _due(self, context: ToolContext, point: Checkpoint) -> bool:
        """Whether ``point`` is to be consulted now; if so, it is marked started.

        Marked before anything is awaited, so the other calls of the same step, run side
        by side, see it."""
        if point not in self._settings.points:
            return False
        run = self._run(context)
        if (
            point in run.started
            or not self._is_heavy(turn_so_far(context))
            or point in points_passed(context)
        ):
            return False
        run.started.add(point)
        return True

    async def _review(self, context: ToolContext, material: str) -> Optional[str]:
        question = wording.REVIEW_QUESTION.format(checklist=self._settings.review_checklist)
        material = wording.REVIEW_MATERIAL.format(
            material=within(material, self._settings.context_chars)
        )
        return await self._consult(context, Checkpoint.REVIEW, question, material)

    async def _consult(
        self, context: ToolContext, point: Checkpoint, question: str, material: str
    ) -> Optional[str]:
        consulted = await consult(self._advisor, context, point, question, material)
        if consulted is None:
            logger.warning(
                "advisor checkpoint %s skipped: no advisor or no budget left", point.value
            )
            return None
        tool, result = consulted
        cost = (
            self._limits.costs.cost_of_tool(tool.name, result) if self._limits is not None else 0.0
        )
        if self._limits is not None:
            self._limits.budget(context.invocation_id).cost_usd += cost
        record(context, point, cost)
        guidance = guidance_of(result)
        logger.info(
            "advisor checkpoint %s: %s",
            point.value,
            "consulted" if guidance else result.get("status"),
        )
        return guidance


def _held(tool_name: str, guidance: Optional[str]) -> Optional[dict[str, Any]]:
    """A deliverable's call held with its review, or None to let it run."""
    if guidance is None:
        return None
    instruction = wording.HELD_INSTRUCTION.format(tool=tool_name)
    return {"status": HELD_STATUS, CHECKPOINT_KEY: mark(Checkpoint.REVIEW, guidance, instruction)}


def _step_of(context: ToolContext) -> Optional[str]:
    """The id of the model reply that made this call: one step of the run."""
    for event in run_events(context):
        parts = (event.content.parts if event.content else None) or []
        if any(
            part.function_call is not None and part.function_call.id == context.function_call_id
            for part in parts
        ):
            return event.id
    return None


def _answer(response: LlmResponse) -> Optional[str]:
    """The text of a reply that ends the turn: whole, with no call and no error."""
    if not _ends_turn(response) or response.content is None:
        return None
    text = "".join(part.text or "" for part in response.content.parts or [] if not part.thought)
    return text if text.strip() else None


def _ends_turn(response: LlmResponse) -> bool:
    """A whole reply with no tool call, not cut at the output limit, with no error, and
    not the last call of a paused run."""
    if (
        response.partial
        or response.error_code
        or response.finish_reason == types.FinishReason.MAX_TOKENS
    ):
        return False
    if wire_names.PAUSED in (response.custom_metadata or {}):
        return False
    parts = (response.content.parts if response.content else None) or []
    return not any(part.function_call is not None for part in parts)
