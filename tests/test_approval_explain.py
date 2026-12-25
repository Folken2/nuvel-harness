"""``explain``: the gate's layers, one step each, and the gate's own answer.

Agreement first: every call in a table goes through a real run with the gate, and through
``explain`` with the same policy, settings and classifier answer. Both must say the same
thing: whether it runs, and the reason on the card. Then each layer settling on its own.
"""

import asyncio
import itertools
from collections.abc import AsyncGenerator, Mapping

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import Event
from google.adk.labs.classifiers import (
    BaseClassifier,
    BinaryAnswer,
    ClassifierInput,
    ClassifierResponse,
    Question,
)
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from harness.approval import (
    NOT_ASKED_FOR_REASON,
    Action,
    ActionReader,
    Allowance,
    ApprovalGate,
    ApprovalSettings,
    Policy,
    Verdict,
)
from harness.approval.explain import IN_TASK_REASON, explain
from harness.approval.layers import LAYERS
from harness.approval.policy import CHANGES_REASON, DELETES_REASON, SENDS_REASON, TOO_LONG_REASON
from harness.plugins.approval import ApprovalPlugin
from harness.runs.hand_back import HANDED_BACK_REASON
from harness.runs.resume import CONFIRMATION_CALL

APP, USER, SESSION = "probe", "alice", "s1"
USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=1)
THRESHOLD = 0.5
SECOND = "Runs a script its own text could talk the classifier into"


def _second(action: Action) -> Verdict | None:
    return Verdict("ask", SECOND) if action.key == "run_script" else None


POLICY = Policy(read_only={}, trusted_hints=frozenset(), second_checks=(_second,))
HINTS: dict[str, frozenset[str]] = {"tidy_notes": frozenset({"destructiveHint"})}
LONG = {"text": "x" * 25_000}

# name, the tool it calls, its arguments
CALLS = [
    ("lookup_notes", "lookup_notes", {}),
    ("send_note", "send_note", {"to": "ana"}),
    ("delete_note", "delete_note", {"id": 1}),
    ("update_record", "update_record", {"id": 1}),
    ("update_record_long", "update_record", LONG),
    ("tidy_notes", "tidy_notes", {}),
    ("run_script", "run_script", {"code": "1"}),
]
SETTINGS = {
    "smart": ApprovalSettings(),
    "strict": ApprovalSettings(mode="strict"),
    "off": ApprovalSettings(mode="off"),
    "always": ApprovalSettings(allowed=frozenset({"update_record", "send_note", "run_script"})),
    "here": ApprovalSettings(allowed_here=frozenset({Allowance("update_record"), Allowance("send_note")})),
    "here_covers": ApprovalSettings(
        allowed_here=frozenset({Allowance("update_record"), Allowance("send_note")}), here_covers_always_ask=True
    ),
}
PRODUCT = Verdict("ask", "The run read outside content")


class FixedRisk(BaseClassifier):
    model: str = "fixed"
    risk: float = 0.0

    async def classify(self, *, input: ClassifierInput, questions: Mapping[str, Question]) -> ClassifierResponse:
        return ClassifierResponse(answers={name: BinaryAnswer(probability=self.risk) for name in questions})


class OneCall(BaseLlm):
    model: str = "scripted"
    call: tuple = ()

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        made = any(part.function_call for content in llm_request.contents for part in content.parts or [])
        name, args = self.call
        part = types.Part(text="done") if made else types.Part(function_call=types.FunctionCall(id="c0", name=name, args=args))
        yield LlmResponse(content=types.Content(role="model", parts=[part]), usage_metadata=USAGE)


class Act(BaseTool):
    def __init__(self, name: str, ran: list) -> None:
        super().__init__(name=name, description=f"{name} for the test.")
        self.ran = ran

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(name=self.name, description=self.description)

    async def run_async(self, *, args: dict, tool_context) -> dict:
        self.ran.append(self.name)
        return {"ok": True}


async def _hints(actions: list[Action]) -> dict[str, frozenset[str]]:
    return {action.key: HINTS[action.key] for action in actions if action.key in HINTS}


async def _through_the_gate(tool: str, args: dict, settings: ApprovalSettings, product: bool, risk: float):
    """Whether the call ran, and the card's reason if it asked."""
    ran: list[str] = []
    gate = ApprovalGate(
        threshold=THRESHOLD,
        reader=ActionReader(),
        policy=POLICY,
        classifier_for=lambda _key: FixedRisk(risk=risk),
        hints_for=_hints,
        api_key_for=lambda _state: "",
        settings_of=lambda _state: settings,
        asks_also=(lambda _actions, _context: PRODUCT) if product else None,
    )
    app = App(
        name=APP,
        root_agent=LlmAgent(name=APP, model=OneCall(call=(tool, args)), tools=[Act(tool, ran)]),
        plugins=[ApprovalPlugin(gate)],
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    sessions = InMemorySessionService()
    await sessions.create_session(app_name=APP, user_id=USER, session_id=SESSION)
    message = types.Content(role="user", parts=[types.Part(text="go")])
    events: list[Event] = [
        e async for e in Runner(app=app, session_service=sessions).run_async(user_id=USER, session_id=SESSION, new_message=message)
    ]
    cards = [c for e in events for c in e.get_function_calls() if c.name == CONFIRMATION_CALL]
    reason = cards[-1].args["toolConfirmation"]["payload"]["reason"] if cards else None
    return bool(ran), reason


def _actions(tool: str, args: dict) -> list[Action]:
    return ActionReader().actions_of(tool, args)


@pytest.mark.parametrize(
    "call,settings_name,product,risk",
    list(itertools.product(CALLS, SETTINGS, (False, True), (0.2, 0.9))),
    ids=lambda value: value[0] if isinstance(value, tuple) else str(value),
)
def test_explain_and_the_gate_agree(call, settings_name, product, risk):
    _name, tool, args = call
    settings = SETTINGS[settings_name]
    ran, card_reason = asyncio.run(_through_the_gate(tool, args, settings, product, risk))
    explained = explain(
        POLICY,
        _actions(tool, args),
        {tool: HINTS.get(tool, frozenset())},
        settings,
        asks_also=PRODUCT if product else None,
        risk=risk,
        threshold=THRESHOLD,
    )
    assert explained.result == ("runs" if ran else "asks")
    if not ran:
        assert explained.reason == card_reason
    assert [step.layer for step in explained.steps] == list(LAYERS)


def _explain(tool: str, args: dict | None = None, settings: ApprovalSettings | None = None, **known):
    return explain(
        POLICY, _actions(tool, args or {}), {tool: HINTS.get(tool, frozenset())}, settings or ApprovalSettings(), **known
    )


def _outcomes(explained) -> dict[str, str]:
    return {step.layer: step.outcome for step in explained.steps}


def test_mode_off_settles_it_and_nothing_after_is_reached():
    explained = _explain("delete_note", settings=ApprovalSettings(mode="off"))
    assert (explained.result, explained.settled_by) == ("runs", "mode")
    assert all(outcome == "not_reached" for layer, outcome in _outcomes(explained).items() if layer != "mode")


def test_a_rule_that_asks_settles_it():
    explained = _explain("delete_note")
    assert (explained.result, explained.settled_by, explained.reason) == ("asks", "policy", DELETES_REASON)
    assert _outcomes(explained)["classifier"] == "not_reached"


def test_strict_asks_for_what_smart_would_rate():
    explained = _explain("update_record", settings=ApprovalSettings(mode="strict"))
    assert (explained.result, explained.settled_by, explained.reason) == ("asks", "policy", CHANGES_REASON)


def test_the_classifier_is_not_run_but_said_to_decide():
    explained = _explain("update_record")
    assert (explained.result, explained.settled_by) == ("would_ask", "classifier")
    assert _outcomes(explained)["policy"] == "passes"
    assert _explain("update_record", risk=0.1).result == "runs"
    assert _explain("update_record", risk=0.8).result == "asks"


def test_always_and_this_conversation_both_answer_the_policy():
    always = _explain("update_record", settings=ApprovalSettings(allowed=frozenset({"update_record"})))
    here = _explain("update_record", settings=ApprovalSettings(allowed_here=frozenset({Allowance("update_record")})))
    assert (always.result, always.settled_by) == ("runs", "allowed")
    assert (here.result, here.settled_by) == ("runs", "allowed")
    assert "for good" in always.reason and "in this conversation" in here.reason


def test_only_an_allowance_for_good_lifts_the_products_own_reason():
    always = _explain(
        "update_record", settings=ApprovalSettings(allowed=frozenset({"update_record"})), asks_also=PRODUCT
    )
    assert always.result == "runs" and _outcomes(always)["product"] == "lifted"
    here = _explain(
        "update_record", settings=ApprovalSettings(allowed_here=frozenset({Allowance("update_record")})), asks_also=PRODUCT
    )
    assert (here.result, here.settled_by, here.reason) == ("asks", "product", PRODUCT.reason)


def test_a_handed_back_call_asks_unless_allowed_for_good():
    asked = _explain("lookup_notes", handed_back=True)
    assert (asked.result, asked.settled_by, asked.reason) == ("asks", "handed_back", HANDED_BACK_REASON)
    here = _explain(
        "lookup_notes", settings=ApprovalSettings(allowed_here=frozenset({Allowance("lookup_notes")})), handed_back=True
    )
    assert here.settled_by == "handed_back"
    lifted = _explain(
        "lookup_notes", settings=ApprovalSettings(allowed=frozenset({"lookup_notes"})), handed_back=True
    )
    assert lifted.result == "runs" and _outcomes(lifted)["handed_back"] == "lifted"


def test_too_long_and_the_second_check_settle_before_the_classifier():
    long = _explain("update_record", LONG)
    assert (long.result, long.settled_by, long.reason) == ("asks", "too_long", TOO_LONG_REASON)
    second = _explain("run_script", {"code": "1"})
    assert (second.result, second.settled_by, second.reason) == ("asks", "second_check", SECOND)


def test_after_outside_content_the_second_question_decides():
    known = {"risk": 0.1, "read_outside": True, "authorisation_threshold": 0.6}
    assert _explain("update_record", **known).result == "would_ask"
    not_asked = _explain("update_record", authorised=0.2, **known)
    assert (not_asked.result, not_asked.settled_by, not_asked.reason) == ("asks", "authorised", NOT_ASKED_FOR_REASON)
    assert _explain("update_record", authorised=0.9, **known).result == "runs"
    # Nothing it does can leave its sandbox: it runs, and one not rated safe still asks.
    assert _explain("update_record", confined=True, authorised=0.0, **known).result == "runs"
    assert _explain("update_record", confined=True, **{**known, "risk": 0.9}).result == "asks"
    # Nothing read from outside: the second question isn't asked.
    assert _outcomes(_explain("update_record", risk=0.1, authorisation_threshold=0.6))["authorised"] == "passes"


def test_in_a_background_task_a_call_that_asks_is_refused_or_handed_back():
    refused = _explain("send_note", in_task=True)
    assert (refused.result, refused.settled_by, refused.reason) == ("refused", "task", IN_TASK_REASON)
    handed = _explain("send_note", in_task=True, hand_back=True)
    assert (handed.result, handed.settled_by, handed.reason) == ("asks", "task", SENDS_REASON)
    assert _explain("lookup_notes", in_task=True).result == "runs"
