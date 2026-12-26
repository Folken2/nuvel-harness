"""Why the gate would run a call or ask about it, layer by layer.

For an operator: given a call (its actions, their hints) and the settings, ``explain`` runs
the gate's own layers in the gate's own order (``settle`` in layers.py, which the gate
calls too) and returns one step per layer, which layer settled the call, and why.

What needs a model isn't run: the classifier and the question whether the person asked for
the call are reported as ``would_ask`` unless their answers are given (``risk``,
``authorised``), and folded in exactly as the gate folds them. What the product's own
check would say (``asks_also``), whether the call came back from a background task, and
whether the run read outside content are the caller's to say, from the product or from a
recorded decision, so a past call can be explained from what was kept about it.

Pure: no network.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal, Optional

from .actions import Action
from .gate import NOT_ASKED_FOR_REASON
from .layers import LAYERS, Layer, Step, settle
from .policy import Policy, Verdict
from .settings import ApprovalSettings

__all__ = ["Explanation", "explain"]

Result = Literal["runs", "asks", "refused", "would_ask"]

IN_TASK_REASON = "A background task can't ask, so it doesn't run there"
HANDED_BACK_TO_PARENT = "Handed back to the conversation that started the task, which asks"
CLASSIFIER_REASON = "The classifier rates whether it has an effect outside the chat"
CONFINED_REASON = "Nothing it does can leave its sandbox, so who asked for it isn't checked"
AUTHORISED_REASON = "After outside content, whether the person asked for it"
_SETTLES = frozenset({"runs", "asks", "refused", "would_ask"})


@dataclass(frozen=True)
class Explanation:
    # What happens to the call, or would_ask where a model's answer decides it.
    result: Result
    reason: str
    # The layer that settled it: the last one that decided, in the gate's order.
    settled_by: Layer
    # One per layer, in the gate's order (layers.LAYERS).
    steps: tuple[Step, ...]


def explain(
    policy: Policy,
    actions: list[Action],
    hints: Mapping[str, frozenset[str]],
    settings: ApprovalSettings,
    *,
    asks_also: Optional[Verdict] = None,
    handed_back: bool = False,
    risk: Optional[float] = None,
    threshold: float = 0.5,
    read_outside: bool = False,
    confined: bool = False,
    authorised: Optional[float] = None,
    authorisation_threshold: Optional[float] = None,
    in_task: bool = False,
    hand_back: bool = False,
) -> Explanation:
    """``asks_also`` is what the product's own check says for this call (None: nothing).
    ``risk`` and ``authorised`` are the classifier's answers, if known; ``threshold`` and
    ``authorisation_threshold`` are the gate's. ``confined`` is what the gate's own
    ``confined`` says of the call. ``in_task`` explains the call in a
    background task, whose gate was built with ``hand_back`` or not."""
    settled = settle(
        policy,
        actions,
        hints,
        settings,
        asks_also=(lambda: asks_also) if asks_also is not None else None,
        handed_back=handed_back,
    )
    verdict = settled.verdict
    steps = list(settled.steps)
    result: Result = "runs" if verdict.kind == "run" else "asks"
    reason = verdict.reason

    if verdict.kind == "classify":
        if risk is None:
            steps.append(Step("classifier", "would_ask", CLASSIFIER_REASON))
            result = "would_ask"
        elif risk < threshold:
            steps.append(Step("classifier", "runs", f"Rated {risk:.2f}, under {threshold:.2f}"))
            result = "runs"
            if authorisation_threshold is not None and read_outside and confined:
                steps.append(Step("authorised", "passes", CONFINED_REASON))
            elif authorisation_threshold is not None and read_outside:
                if authorised is None:
                    steps.append(Step("authorised", "would_ask", AUTHORISED_REASON))
                    result = "would_ask"
                elif authorised < authorisation_threshold:
                    steps.append(Step("authorised", "asks", NOT_ASKED_FOR_REASON))
                    result, reason = "asks", NOT_ASKED_FOR_REASON
                else:
                    steps.append(Step("authorised", "passes", f"Asked for, {authorised:.2f}"))
            elif authorisation_threshold is not None:
                steps.append(Step("authorised", "passes", "Nothing read from outside since the person wrote"))
        else:
            steps.append(Step("classifier", "asks", f"{verdict.reason} (rated {risk:.2f})"))
            result = "asks"

    if in_task and result == "asks":
        if hand_back:
            steps.append(Step("task", "asks", HANDED_BACK_TO_PARENT))
        else:
            steps.append(Step("task", "refused", IN_TASK_REASON))
            result, reason = "refused", IN_TASK_REASON

    return _explanation(result, reason, steps)


def _explanation(result: Result, reason: str, taken: list[Step]) -> Explanation:
    deciding = [step for step in taken if step.outcome in _SETTLES]
    settled_by = deciding[-1].layer if deciding else "policy"
    by_layer = {step.layer: step for step in taken}
    after = False
    steps = []
    for layer in LAYERS:
        step = by_layer.get(layer)
        if step is None:
            step = Step(layer, "not_reached" if after else "passes")
        steps.append(step)
        after = after or layer == settled_by
    if not reason and deciding:
        reason = deciding[-1].reason
    return Explanation(result, reason, settled_by, tuple(steps))
