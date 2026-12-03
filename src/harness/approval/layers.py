"""The gate's decision before any classifier, layer by layer, in the gate's own order.

The gate (gate.py) and ``explain`` (explain.py) both call ``settle``, so what an operator
is told about a call is what the gate does with it: there is one sequence, not two.

1. ``mode``: off runs everything.
2. ``allowed``: a call whose actions the person has all allowed, for good or in this
   conversation, runs (``Policy.allowed_by_person``).
3. ``policy``: each action's rule (``Policy.verdict_of``); any that asks decides, all that
   run decide, the rest go to the classifier (or ask, in mode strict).
4. ``product``: the product's own reason to ask for a call the policy would run
   (``asks_also``). Only an allowance for good lifts it.
5. ``handed_back``: a call a background task handed back asks, unless allowed for good.
6. ``too_long``: a call too long to rate whole asks rather than have part of it rated.
7. ``second_check``: a check that asks on its own where the call's text could steer the
   classifier.

What comes after (the classifier, the question whether the person asked for the call, and
what a background task does with a call that asks) needs a model or the run: the gate does
it, and ``explain`` reports it from what it is told.

Pure: no network, no ADK.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, Optional

from ..runs.hand_back import HANDED_BACK_REASON
from .actions import Action
from .policy import CHANGES_REASON, TOO_LONG_REASON, Policy, Verdict
from .settings import ApprovalSettings

Layer = Literal[
    "mode",
    "allowed",
    "policy",
    "product",
    "handed_back",
    "too_long",
    "second_check",
    "classifier",
    "authorised",
    "task",
]
# The gate's order. The last three are the gate's alone: they need a model or the run.
LAYERS: tuple[Layer, ...] = (
    "mode",
    "allowed",
    "policy",
    "product",
    "handed_back",
    "too_long",
    "second_check",
    "classifier",
    "authorised",
    "task",
)

# What one layer did with the call:
# - runs, asks, refused: it settled the call;
# - passes: it had nothing to say and the call went on;
# - lifted: it would have asked, and the person's answer for good took that away;
# - would_ask: it needs a model to answer, and wasn't run;
# - not_reached: an earlier layer settled the call.
Outcome = Literal["runs", "asks", "refused", "passes", "lifted", "would_ask", "not_reached"]

# Past this the call asks rather than have part of it rated: about 6k tokens, $0.0003.
CLASSIFIER_INPUT_LIMIT = 24_000


def too_long(actions: list[Action]) -> bool:
    return len(json.dumps([action.args for action in actions], default=str)) > CLASSIFIER_INPUT_LIMIT


@dataclass(frozen=True)
class Step:
    layer: Layer
    outcome: Outcome
    reason: str = ""


@dataclass(frozen=True)
class Settled:
    # What the gate does next: run, ask, or rate the call with the classifier.
    verdict: Verdict
    # One per layer up to second_check, in the gate's order.
    steps: tuple[Step, ...]


def allowed_for_good(actions: list[Action], settings: ApprovalSettings) -> bool:
    """The person's standing answer: every action allowed for good. A call that takes no
    action counts as allowed, as it always has in the gate."""
    return not actions or all(action.readable and action.key in settings.allowed for action in actions)


def settle(
    policy: Policy,
    actions: list[Action],
    hints: Mapping[str, frozenset[str]],
    settings: ApprovalSettings,
    *,
    asks_also: Optional[Callable[[], Optional[Verdict]]] = None,
    handed_back: bool = False,
) -> Settled:
    """The layers before the classifier. ``asks_also`` is called only where the gate would
    call the product's own check: the policy would run the call, the mode isn't off, and
    the person hasn't allowed it for good."""
    verdict = policy.decide(actions, hints, settings)
    steps: list[Step] = []
    always = allowed_for_good(actions, settings)

    if settings.mode == "off":
        steps.append(Step("mode", "runs", "Approvals are off"))
    else:
        steps.append(Step("mode", "passes", f"Mode {settings.mode}"))
        if policy.allowed_by_person(actions, hints, settings):
            scope = "for good" if always else "in this conversation"
            steps.append(Step("allowed", "runs", f"The person allowed this {scope}"))
        else:
            steps.append(Step("allowed", "passes"))
            steps.append(_policy_step(verdict, settings))

    if asks_also is not None and verdict.kind == "run" and settings.mode != "off":
        if always:
            steps.append(Step("product", "lifted", "Allowed for good"))
        else:
            own = asks_also()
            steps.append(Step("product", "asks", own.reason) if own else Step("product", "passes"))
            verdict = own or verdict
    if handed_back and settings.mode != "off":
        if always:
            steps.append(Step("handed_back", "lifted", "Allowed for good"))
        else:
            verdict = Verdict("ask", HANDED_BACK_REASON)
            steps.append(Step("handed_back", "asks", HANDED_BACK_REASON))

    if verdict.kind == "classify" and too_long(actions):
        verdict = Verdict("ask", TOO_LONG_REASON)
        steps.append(Step("too_long", "asks", TOO_LONG_REASON))
    if verdict.kind == "classify":
        # The classifier only advises on what its input can steer.
        second = next((v for v in map(policy.second_check, actions) if v), None)
        if second is not None:
            verdict = second
            steps.append(Step("second_check", _outcome(second), second.reason))
        else:
            steps.append(Step("second_check", "passes"))
    return Settled(verdict, tuple(steps))


def _policy_step(verdict: Verdict, settings: ApprovalSettings) -> Step:
    if verdict.kind == "classify":
        return Step("policy", "passes", f"{verdict.reason}: the classifier rates it")
    if verdict.kind == "ask" and settings.mode == "strict" and verdict.reason == CHANGES_REASON:
        # What the classifier would rate in smart asks in strict.
        return Step("policy", "asks", f"{verdict.reason} (mode strict)")
    return Step("policy", _outcome(verdict), verdict.reason)


def _outcome(verdict: Verdict) -> Outcome:
    return "runs" if verdict.kind == "run" else "asks" if verdict.kind == "ask" else "passes"
