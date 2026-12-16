"""What the advisor is asked at each checkpoint, and what the agent is told with its
answer. Written for a small agent model: each says what to do with the guidance."""

from __future__ import annotations

PLAN_BRIEF = """\
Checkpoint: plan. I have read the inputs for this task and am about to start the work. \
Check my approach before I start, in a short numbered plan:
1. What the person asked for, and what the result must contain.
2. How the data must be cleaned before any figure is computed: duplicates, missing or \
malformed values, ambiguous dates or units, rows cut off at the end. What to tell the \
person about each.
3. Which figures to compute in code, not by hand, and how to check they agree.
4. The assumptions, exclusions and limitations to state, and where.
5. The mistakes most likely in this task."""

REVIEW_QUESTION = """\
Checkpoint: review. Before this reaches the person, check it against this checklist:
{checklist}

List each problem with its fix, most serious first, quoting the words to change. If \
nothing needs fixing, say so in one line."""

REVIEW_MATERIAL = "What is about to reach the person:\n{material}"

PLAN_MATERIAL = "The result of `{tool}`, which I just read:\n{material}"

PLAN_INSTRUCTION = (
    "A stronger advisor checked your approach before you start. Follow each point of"
    " its guidance in the work. Where your own evidence contradicts a point, follow the"
    " evidence and tell the person why."
)

HELD_INSTRUCTION = (
    "Not handed over yet: a stronger advisor reviewed it first. Fix every problem the"
    " review lists, then call `{tool}` again with the corrected version. If the review"
    " found nothing, call it again unchanged."
)

ANSWER_INSTRUCTION = (
    "A stronger advisor reviewed your answer above, which the person has already seen."
    " If the review lists problems, write the corrections now, saying plainly what"
    " changed and why; don't repeat what stands. If it found none, say in one short"
    " line that the answer was checked."
)

ANSWER_NOTE = "Advisor review of your answer:\n{guidance}\n\n{instruction}"
