"""What the agent reads about model_consult: when to ask, in concrete triggers.

ADK's own wording asks the agent to consult before any substantive work and again
before finishing, which on a chat assistant means nearly every turn. Asking the model to
judge when it is unsure fails the other way: a small model is confident when it is
wrong, so it never asks. So ours names the moments, each one the model can recognise
without judging its own work: a deliverable, figures in prose, a long plan, two failed
attempts, the person asking. It says so in both places the model reads: the tool's
description and a line added to the instruction.

The harness's checkpoints (``checkpoints/``) consult at the plan and the review of a heavy
turn whether or not the model asks; this wording covers the moments between them.
"""

from __future__ import annotations

TOOL_DESCRIPTION = """\
Ask a stronger advisor model to check your next step. The advisor reads this \
whole conversation, your instructions and your tools' results, so ask the \
specific decision and don't restate the task. It gives back a plan or a \
correction: you still do the work.

Call it when any of these is true:
- you are about to hand over a document, deck, page or report;
- your reply states figures (totals, shares, averages, changes);
- the work needs more than three steps and you haven't settled the plan;
- an approach failed twice, or results don't fit what you expected;
- the person asks you to check with it.
Otherwise don't: it is limited per turn and costs more than your own steps.\
"""

EXECUTOR_INSTRUCTION = """\
You have a `model_consult` tool that asks a stronger model to check your work. \
Call it, without waiting to feel unsure, when you are about to hand over a \
document, deck, page or report; when your reply states figures; when a task \
needs more than three steps and the plan isn't settled; when an approach \
failed twice or results don't fit; or when the person asks. Don't call it for \
greetings, lookups or short replies with no figures.

Ask one concrete question and say what you plan to do. Do what the advice \
says; where your own evidence contradicts it, follow the evidence and tell the \
person what you found. When it says the budget is used up or the advisor \
can't be reached, carry on without it.\
"""
