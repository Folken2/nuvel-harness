"""The gate asks the effects question a product gives for a call, through a real run."""

import asyncio
from collections.abc import Mapping

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.labs.classifiers import Binary, BinaryAnswer, ClassifierInput, ClassifierResponse, Question
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from harness.approval import Action, ActionReader, ApprovalGate, ApprovalSettings, Policy
from harness.approval.gate import QUESTION
from harness.plugins.approval import ApprovalPlugin
from test_approval_authorisation import Act, ByQuestion, ScriptedLlm

SANDBOXED = Binary(instructions="Does this sandboxed program try to get out?", criteria="It tries to get out.")


class Recording(ByQuestion):
    """Answers by the question's instructions, and keeps which were asked."""

    by_text: dict = {}
    asked: list = []

    async def classify(self, *, input: ClassifierInput, questions: Mapping[str, Question]) -> ClassifierResponse:
        texts = [question.instructions for question in questions.values()]
        self.asked.extend(texts)
        return ClassifierResponse(answers={name: BinaryAnswer(probability=self.by_text[text]) for name, text in zip(questions, texts)})


async def _no_hints(_actions: list[Action]) -> dict[str, frozenset[str]]:
    return {}


def _question_for(actions: list[Action]) -> Binary | None:
    return SANDBOXED if all(action.key == "run_code" for action in actions) else None


async def _run(script: list) -> tuple[list[str], list[str]]:
    ran: list[str] = []
    # The default question rates both calls risky; the sandbox question rates code safe.
    classifier = Recording(by_text={QUESTION.instructions: 0.9, SANDBOXED.instructions: 0.1}, asked=[])
    gate = ApprovalGate(
        threshold=0.5,
        reader=ActionReader(),
        policy=Policy(read_only={}, trusted_hints=frozenset()),
        classifier_for=lambda _key: classifier,
        hints_for=_no_hints,
        api_key_for=lambda _state: "",
        settings_of=lambda _state: ApprovalSettings(),
        question_for=_question_for,
    )
    app = App(
        name="probe",
        root_agent=LlmAgent(name="probe", model=ScriptedLlm(script=script), tools=[Act(n, ran) for n in ("run_code", "update_record")]),
        plugins=[ApprovalPlugin(gate)],
        resumability_config=ResumabilityConfig(is_resumable=True),
    )
    sessions = InMemorySessionService()
    await sessions.create_session(app_name="probe", user_id="u", session_id="s")
    async for _ in Runner(app=app, session_service=sessions).run_async(
        user_id="u", session_id="s", new_message=types.Content(role="user", parts=[types.Part(text="Hi")])
    ):
        pass
    return ran, classifier.asked


def test_a_call_with_its_own_question_is_rated_by_it():
    ran, asked = asyncio.run(_run([("run_code", {"code": "print(1)"})]))
    assert asked == [SANDBOXED.instructions] and ran == ["run_code"]


def test_any_other_call_gets_the_default_question():
    ran, asked = asyncio.run(_run([("update_record", {"id": 1})]))
    assert asked == [QUESTION.instructions] and ran == []
