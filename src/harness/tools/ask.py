"""ask_person: one question to the person, and the run waits for the answer.

A long-running tool. A valid question returns nothing, so ADK writes no result and
pauses the run (the app is resumable): the stream ends with the call unanswered, and
the web app shows the question. The answer comes
back as this call's function response, which resumes the same invocation, so the
model reads the question and the answer as one call and carries on.

An invalid question gets an error at once, as any tool would, so the model fixes it.
A second question in the same step gets one too: the person answers one at a time.
"""

from __future__ import annotations

from typing import Annotated, Any

from google.adk.tools import ToolContext

from .described import DescribedLongRunningTool
from pydantic import BaseModel, Field, ValidationError

from .. import run_state

__all__ = ["TOOL_NAME"]

TOOL_NAME = "ask_person"
MIN_OPTIONS = 2
MAX_OPTIONS = 4
MAX_QUESTION_CHARS = 300
MAX_LABEL_CHARS = 80
MAX_CONSEQUENCE_CHARS = 120


class AskOption(BaseModel):
    # The lengths are shown in the schema and checked in _problem, which says which
    # option is over: validated here, the model would get pydantic's message instead.
    label: str = Field(
        description='Short choice label, e.g. "1 July, the letter".',
        json_schema_extra={"maxLength": MAX_LABEL_CHARS},
    )
    consequence: str = Field(
        description='Brief impact, e.g. "38 invoices, 11,940 over".',
        json_schema_extra={"maxLength": MAX_CONSEQUENCE_CHARS},
    )
    # Required, with no default: a schema that offered it as optional led the model to
    # leave it out. At most one is true; none is fine when nothing favours one.
    recommended: bool = Field(
        description="True on at most one option when facts favour it; false on all for pure preference."
    )


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _problem(question: str, options: list[Any]) -> str | None:
    """What's wrong with the question, in words for the model, or None."""
    if not _one_line(question):
        return "The question is empty. Ask it in one or two sentences."
    if len(_one_line(question)) > MAX_QUESTION_CHARS:
        return f"The question is over {MAX_QUESTION_CHARS} characters. Shorten it."
    if not MIN_OPTIONS <= len(options) <= MAX_OPTIONS:
        return f"Give {MIN_OPTIONS} to {MAX_OPTIONS} options."
    parsed: list[AskOption] = []
    for number, raw in enumerate(options, start=1):
        try:
            option = AskOption.model_validate(raw)
        except ValidationError:
            return f"Option {number} needs a label, a consequence and recommended (true or false)."
        if not _one_line(option.label) or not _one_line(option.consequence):
            return f"Option {number} needs both a label and a consequence."
        if len(_one_line(option.label)) > MAX_LABEL_CHARS:
            return f"Option {number}'s label is over {MAX_LABEL_CHARS} characters."
        if len(_one_line(option.consequence)) > MAX_CONSEQUENCE_CHARS:
            return f"Option {number}'s consequence is over {MAX_CONSEQUENCE_CHARS} characters."
        parsed.append(option)
    if sum(option.recommended for option in parsed) > 1:
        return "Mark at most one option as recommended."
    labels = [_one_line(option.label).lower() for option in parsed]
    if len(set(labels)) != len(labels):
        return "Two options have the same label."
    return None


def ask_person(
    question: str,
    options: Annotated[list[AskOption], Field(min_length=MIN_OPTIONS, max_length=MAX_OPTIONS)],
    tool_context: ToolContext,
) -> dict[str, Any] | None:
    """Asks the person one decision question and pauses for their reply.

    Use only when a real decision is needed to avoid wasted work or unwanted
    outcomes (e.g. conflicting sources, distinct approaches, or when a tool
    asks for confirmation). Skip it for things you can check yourself or routine
    next steps.

    Ask one question at a time and don't repeat it in your reply text. Returns
    {"answer": "...", "option": "picked label or null", "files": ["attached
    conversation file names, if any"]}.

    Args:
      question: 1-2 plain sentences in the user's language with the facts needed to decide.
      options: Choices the person can pick from (they can also type a custom reply).
    """
    problem = _problem(question, options)
    if problem:
        return {"error": f"{problem} The question was not asked."}
    if tool_context.state.get(run_state.ASKED):
        return {"error": "You already asked a question in this step. Ask one at a time."}
    tool_context.state[run_state.ASKED] = True
    # Nothing: ADK writes no result and the run pauses until the person answers.
    return None


def ask_tools() -> list:
    return [DescribedLongRunningTool(ask_person)]
