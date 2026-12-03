"""A background task hands a call that needs approval back to the run that started it.

Through real runs: a scripted model makes its calls in order, the approval gate decides,
and the task's frames are read by its progress the way the board reads them.
"""

import asyncio
from collections.abc import AsyncGenerator, Callable

from google.adk.agents import LlmAgent
from google.adk.apps import App, ResumabilityConfig
from google.adk.events import Event
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.adk.tools.base_tool import BaseTool
from google.genai import types

from harness import wire_names
from harness.approval import Action, ActionReader, Allowance, ApprovalGate, ApprovalSettings, Policy
from harness.approval.gate import IN_TASK_NOTE
from harness.approval.policy import Verdict
from harness.plugins import HandBackPlugin
from harness.plugins.approval import ApprovalPlugin
from harness.runs import HandedBack, RunRegistry, TaskBoard
from harness.runs.hand_back import (
    CALL_ID_PREFIX,
    HANDED_BACK,
    HANDED_BACK_REASON,
    PARENT_NOTE,
    is_handed_back,
)
from harness.runs.registry import Run, RunKey, RunStatus
from harness.runs.resume import CONFIRMATION_CALL
from harness.runs.run_scope import RunScope, reset_run_scope, set_run_scope
from harness.runs.steering import Steer, is_run_written, read_from, steer_event, steer_id_of
from harness.runs.task_progress import TaskProgress
from harness.replies.agent_note import NOTE_CALL

APP = "probe"
USER = "alice"
SESSION = "s1"
USAGE = types.GenerateContentResponseUsageMetadata(prompt_token_count=10, candidates_token_count=1)
NOTE_ARGS = {"to": "ana", "text": "The figures are in."}


class ScriptedLlm(BaseLlm):
    """Makes ``script``'s calls one after another, then talks. Counts its calls."""

    model: str = "scripted"
    script: list = []
    calls: list = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        self.calls.append(len(llm_request.contents))
        made = sum(
            1
            for content in llm_request.contents
            for part in content.parts or []
            if part.function_call and not is_handed_back(part.function_call.id)
        )
        if made < len(self.script):
            name, args = self.script[made]
            parts = [types.Part(function_call=types.FunctionCall(id=f"c{made}", name=name, args=args))]
        else:
            parts = [types.Part(text="done")]
        yield LlmResponse(content=types.Content(role="model", parts=parts), usage_metadata=USAGE)


class Act(BaseTool):
    def __init__(self, name: str, ran: list) -> None:
        super().__init__(name=name, description=f"{name} for the test.")
        self.ran = ran

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(name=self.name, description=self.description)

    async def run_async(self, *, args: dict, tool_context) -> dict:
        self.ran.append((self.name, dict(args)))
        return {"ok": True}


async def _no_hints(_actions: list[Action]) -> dict[str, frozenset[str]]:
    return {}


def _gate(
    *,
    hand_back: bool,
    settings: ApprovalSettings | None = None,
    asks_also: Callable[[list[Action], object], Verdict | None] | None = None,
) -> ApprovalGate:
    # send_note sends: the policy always asks. lookup is read only.
    return ApprovalGate(
        threshold=0.5,
        reader=ActionReader(),
        policy=Policy(read_only={"lookup": "it only reads"}, trusted_hints=frozenset()),
        classifier_for=lambda _key: None,  # type: ignore[arg-type,return-value]
        hints_for=_no_hints,
        api_key_for=lambda _state: "",
        settings_of=lambda _state: settings or ApprovalSettings(),
        hand_back=hand_back,
        asks_also=asks_also,  # type: ignore[arg-type]
    )


class Probe:
    """One session of the probe app: runs turns, answers cards."""

    def __init__(self, script: list, gate: ApprovalGate, *, state: dict | None = None, hand_back_plugin: bool = False) -> None:
        self.ran: list = []
        self.model = ScriptedLlm(script=script, calls=[])
        plugins = [HandBackPlugin()] if hand_back_plugin else []
        self.app = App(
            name=APP,
            root_agent=LlmAgent(
                name=APP, model=self.model, tools=[Act(n, self.ran) for n in ("send_note", "lookup")]
            ),
            plugins=[*plugins, ApprovalPlugin(gate)],
            resumability_config=ResumabilityConfig(is_resumable=True),
        )
        self.sessions = InMemorySessionService()
        self.state = state or {}

    async def start(self) -> None:
        await self.sessions.create_session(app_name=APP, user_id=USER, session_id=SESSION, state=self.state)

    async def turn(self, message: types.Content, invocation_id: str | None = None) -> list[Event]:
        runner = Runner(app=self.app, session_service=self.sessions)
        return [
            event
            async for event in runner.run_async(
                user_id=USER, session_id=SESSION, new_message=message, invocation_id=invocation_id
            )
        ]


def _say(text: str) -> types.Content:
    return types.Content(role="user", parts=[types.Part(text=text)])


def _answers(events: list[Event], name: str) -> list[dict]:
    return [r.response or {} for e in events for r in e.get_function_responses() if r.name == name]


def _cards(events: list[Event]) -> list:
    return [c for e in events for c in e.get_function_calls() if c.name == CONFIRMATION_CALL]


def _frames(events: list[Event]) -> list[str]:
    return [f"data: {event.model_dump_json(exclude_none=True, by_alias=True)}\n\n" for event in events]


async def _task_run(*, hand_back: bool) -> tuple[Probe, list[Event]]:
    probe = Probe([("send_note", NOTE_ARGS), ("lookup", {})], _gate(hand_back=hand_back), state={wire_names.TASK_MARK: True})
    await probe.start()
    return probe, await probe.turn(_say("Tell Ana the figures are in, then look it up."))


def test_in_a_task_with_hand_back_the_call_doesnt_run_and_the_task_stops_there():
    async def scenario():
        probe, events = await _task_run(hand_back=True)
        assert probe.ran == []
        [answer] = _answers(events, "send_note")
        assert answer["status"] == HANDED_BACK
        # No card in a task, and the model isn't called again: the task ends at the call.
        assert _cards(events) == [] and len(probe.model.calls) == 1

        progress = TaskProgress()
        for frame in _frames(events):
            progress.apply(frame)
        assert progress.handed_back == ("send_note", NOTE_ARGS)

    asyncio.run(scenario())


def test_without_hand_back_a_task_still_answers_the_call_as_denied_and_goes_on():
    async def scenario():
        probe, events = await _task_run(hand_back=False)
        [answer] = _answers(events, "send_note")
        assert answer == {"status": "denied", "note": IN_TASK_NOTE}
        assert probe.ran == [("lookup", {})] and len(probe.model.calls) == 3

        progress = TaskProgress()
        for frame in _frames(events):
            progress.apply(frame)
        assert progress.handed_back is None and progress.result == "done"

    asyncio.run(scenario())


def _event(author: str, part: types.Part) -> str:
    role = "user" if author == "user" else "model"
    event = Event(author=author, invocation_id="i", content=types.Content(role=role, parts=[part]))
    return _frames([event])[0]


def _call(call_id: str, name: str, args: dict) -> types.Part:
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))


def _response(call_id: str, name: str, response: dict) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(id=call_id, name=name, response=response))


def test_only_a_call_the_tasks_model_made_can_be_handed_back_and_only_the_first():
    handed = {"status": HANDED_BACK, "note": "x"}
    # An answer that claims a hand-back for a call the model never made names nothing.
    progress = TaskProgress()
    progress.apply(_event("user", _response("zz", "send_note", handed)))
    assert progress.handed_back is None

    # Nor for a call of another name under that id.
    progress = TaskProgress()
    progress.apply(_event("probe", _call("c1", "lookup", {})))
    progress.apply(_event("user", _response("c1", "send_note", handed)))
    assert progress.handed_back is None

    # The model's own call is what goes back, whatever the answer says beside it.
    progress = TaskProgress()
    progress.apply(_event("probe", _call("c1", "send_note", {"to": "ana"})))
    progress.apply(_event("probe", _call("c2", "send_note", {"to": "tom"})))
    progress.apply(_event("user", _response("c1", "send_note", {**handed, "args": {"to": "eve"}})))
    progress.apply(_event("user", _response("c2", "send_note", handed)))
    assert progress.handed_back == ("send_note", {"to": "ana"})


class OneHandBack:
    """The board's side, as the parent's plugin reads it: one call waiting, taken once."""

    def __init__(self, handed: HandedBack | None) -> None:
        self.handed = handed
        self.asked: list = []

    def take_handed_back(self, parent: RunKey, can_raise: Callable[[str], bool]) -> HandedBack | None:
        self.asked.append(parent)
        handed, self.handed = self.handed, None
        return handed if handed and can_raise(handed.tool) else None


async def _parent_turn(probe: Probe, tasks: OneHandBack, message: types.Content, invocation_id: str | None = None) -> list[Event]:
    token = set_run_scope(RunScope(key=(APP, USER, SESSION), tasks=tasks))  # type: ignore[arg-type]
    try:
        return await probe.turn(message, invocation_id)
    finally:
        reset_run_scope(token)


def _approve(events: list[Event], confirmed: bool = True) -> types.Content:
    [card] = _cards(events)
    response = types.FunctionResponse(id=card.id, name=CONFIRMATION_CALL, response={"confirmed": confirmed})
    return types.Content(role="user", parts=[types.Part(function_response=response)])


def test_the_parent_makes_the_same_call_its_gate_asks_and_a_yes_runs_it_once():
    async def scenario():
        probe = Probe([], _gate(hand_back=True), hand_back_plugin=True)
        await probe.start()
        tasks = OneHandBack(HandedBack(task_id="t1", tool="send_note", args=NOTE_ARGS))
        events = await _parent_turn(probe, tasks, _say(f"[Task report] It stopped. {PARENT_NOTE}"))

        [made] = [c for e in events for c in e.get_function_calls() if c.name == "send_note"]
        assert made.id == f"{CALL_ID_PREFIX}t1" and made.args == NOTE_ARGS
        [card] = _cards(events)
        payload = card.args["toolConfirmation"]["payload"]
        assert payload["reason"] == HANDED_BACK_REASON
        assert payload["actions"] == [{"key": "send_note", "args": NOTE_ARGS}]
        # Held: nothing ran, and the model wasn't called in place of the plugin.
        assert probe.ran == [] and probe.model.calls == []

        events = await _parent_turn(probe, tasks, _approve(events), invocation_id=events[-1].invocation_id)
        assert probe.ran == [("send_note", NOTE_ARGS)]
        # Taken once: the model's next call makes nothing more, and the run ends talking.
        assert [p.text for e in events if e.content for p in e.content.parts or [] if p.text] == ["done"]
        assert probe.ran == [("send_note", NOTE_ARGS)]

    asyncio.run(scenario())


def test_a_no_to_a_handed_back_call_is_the_persons_decision():
    async def scenario():
        probe = Probe([], _gate(hand_back=True), hand_back_plugin=True)
        await probe.start()
        tasks = OneHandBack(HandedBack(task_id="t1", tool="send_note", args=NOTE_ARGS))
        events = await _parent_turn(probe, tasks, _say("[Task report] It stopped."))
        events = await _parent_turn(probe, tasks, _approve(events, False), invocation_id=events[-1].invocation_id)
        assert probe.ran == []
        [answer] = _answers(events, "send_note")
        assert answer["status"] == "denied"

    asyncio.run(scenario())


def test_a_handed_back_call_asks_even_where_the_policy_would_run_it_unless_always_allowed_or_off():
    async def scenario():
        # lookup is read only: in the parent's own steps it runs, handed back it asks.
        probe = Probe([], _gate(hand_back=True), hand_back_plugin=True)
        await probe.start()
        events = await _parent_turn(probe, OneHandBack(HandedBack("t1", "lookup", {})), _say("report"))
        assert probe.ran == [] and len(_cards(events)) == 1

        for settings in (
            ApprovalSettings(allowed=frozenset({"send_note"})),
            ApprovalSettings(mode="off"),
        ):
            probe = Probe([], _gate(hand_back=True, settings=settings), hand_back_plugin=True)
            await probe.start()
            events = await _parent_turn(probe, OneHandBack(HandedBack("t1", "send_note", NOTE_ARGS)), _say("report"))
            assert probe.ran == [("send_note", NOTE_ARGS)] and _cards(events) == []

    asyncio.run(scenario())


def test_a_handed_back_call_allowed_only_in_this_conversation_still_asks():
    async def scenario():
        # What the task read may be what led to the call: an allowance for this conversation,
        # even one the product lets cover a send, doesn't skip the question. Only "always" does.
        for here in (
            ApprovalSettings(allowed_here=frozenset({Allowance("lookup")})),
            ApprovalSettings(allowed_here=frozenset({Allowance("send_note")}), here_covers_always_ask=True),
        ):
            for tool, args in (("lookup", {}), ("send_note", NOTE_ARGS)):
                probe = Probe([], _gate(hand_back=True, settings=here), hand_back_plugin=True)
                await probe.start()
                events = await _parent_turn(probe, OneHandBack(HandedBack("t1", tool, args)), _say("report"))
                assert probe.ran == [] and len(_cards(events)) == 1

    asyncio.run(scenario())


def test_a_call_whose_tool_the_parent_hasnt_got_is_not_made():
    async def scenario():
        probe = Probe([], _gate(hand_back=True), hand_back_plugin=True)
        await probe.start()
        tasks = OneHandBack(HandedBack("t1", "delete_everything", {}))
        events = await _parent_turn(probe, tasks, _say("report"))
        assert probe.ran == [] and _cards(events) == [] and len(probe.model.calls) == 1

    asyncio.run(scenario())


def test_the_plugin_does_nothing_outside_a_run_or_in_a_task():
    async def scenario():
        probe = Probe([], _gate(hand_back=True), hand_back_plugin=True)
        await probe.start()
        events = await probe.turn(_say("hi"))
        assert [c for e in events for c in e.get_function_calls()] == []

        probe = Probe([], _gate(hand_back=True), state={wire_names.TASK_MARK: True}, hand_back_plugin=True)
        await probe.start()
        tasks = OneHandBack(HandedBack("t1", "send_note", NOTE_ARGS))
        await _parent_turn(probe, tasks, _say("hi"))
        assert tasks.asked == [] and probe.ran == []

    asyncio.run(scenario())


def _task_frames(handed_back: bool, report: str = "") -> list[str]:
    frames = [_event("probe", _call("c1", "send_note", NOTE_ARGS))]
    answer = {"status": HANDED_BACK} if handed_back else {"ok": True}
    frames.append(_event("user", _response("c1", "send_note", answer)))
    if report:
        frames.append(_event("probe", types.Part(text=report)))
    return frames


def test_the_board_hands_each_call_back_once_after_the_task_ends_and_says_so():
    async def scenario():
        board = TaskBoard(RunRegistry(), max_running=3)
        parent: RunKey = (APP, USER, SESSION)
        run = Run(id="r1")
        task = board.adopt((APP, USER, "s1:t1"), run, {"id": "t1", "parent": SESSION, "description": "Tell Ana"})
        assert task is not None
        for frame in _task_frames(True):
            run.add_frame(frame)
        # Still going: nothing is handed back yet.
        await asyncio.sleep(0)
        assert board.take_handed_back(parent, lambda _tool: True) is None

        run.end(RunStatus.FINISHED)
        await asyncio.wait_for(task.done.wait(), 1)
        view = task.view()
        assert view["status"] == "finished" and view["handed_back"] == {"tool": "send_note", "note": PARENT_NOTE}
        assert "stopped before calling send_note" in task.report()

        assert board.take_handed_back(parent, lambda _tool: True) == HandedBack("t1", "send_note", NOTE_ARGS)
        assert board.take_handed_back(parent, lambda _tool: True) is None
        # Another conversation's run gets nothing of it.
        assert board.take_handed_back((APP, USER, "other"), lambda _tool: True) is None

    asyncio.run(scenario())


def test_a_task_that_handed_nothing_back_reads_as_before():
    async def scenario():
        board = TaskBoard(RunRegistry(), max_running=3)
        run = Run(id="r1")
        task = board.adopt((APP, USER, "s1:t1"), run, {"id": "t1", "parent": SESSION, "description": "Tell Ana"})
        assert task is not None
        for frame in _task_frames(False, report="Sent."):
            run.add_frame(frame)
        run.end(RunStatus.FINISHED)
        await asyncio.wait_for(task.done.wait(), 1)
        assert task.view() == {"task_id": "t1", "description": "Tell Ana", "status": "finished", "steps": 1, "result": "Sent."}
        assert "stopped before" not in task.report()
        assert board.take_handed_back((APP, USER, SESSION), lambda _tool: True) is None

    asyncio.run(scenario())


def test_a_tasks_report_reaches_its_parent_marked_with_the_tools_it_read():
    async def scenario():
        registry = RunRegistry()
        parent: RunKey = (APP, USER, SESSION)
        parent_run = registry.reserve(parent)
        board = TaskBoard(registry, max_running=3)
        run = Run(id="r1")
        task = board.adopt((APP, USER, "s1:t1"), run, {"id": "t1", "parent": SESSION, "description": "Look it up"})
        assert task is not None
        frames = [
            _event("probe", _call("c1", "fetch_page", {})),
            _event("probe", _response("c1", "fetch_page", {"text": "a page"})),
            _event("probe", _call("c2", "lookup", {})),
            _event("probe", _response("c2", "lookup", {"ok": True})),
            _event("probe", _call("n1", NOTE_CALL, {})),
            _event("probe", _response("n1", NOTE_CALL, {})),
            _event("probe", types.Part(text="Found it.")),
        ]
        for frame in frames:
            run.add_frame(frame)
        run.end(RunStatus.FINISHED)
        await asyncio.wait_for(task.done.wait(), 1)
        [steer] = parent_run.inbox.take()
        assert steer.id == "task-t1" and steer.from_run
        # The agent's own note is no read; the order is the names', not the calls'.
        assert steer.read_from == ("fetch_page", "lookup")

        event = steer_event(steer, "inv", None)
        assert is_run_written(event) and read_from(event) == ("fetch_page", "lookup")
        assert steer_id_of(event) == "task-t1"
        # The person's own message carries neither mark.
        own = steer_event(Steer(id="m1", text="hi"), "inv", None)
        assert not is_run_written(own) and read_from(own) == ()

    asyncio.run(scenario())


def test_a_task_the_person_stopped_hands_nothing_back():
    async def scenario():
        board = TaskBoard(RunRegistry(), max_running=3)
        run = Run(id="r1")
        task = board.adopt((APP, USER, "s1:t1"), run, {"id": "t1", "parent": SESSION, "description": "Tell Ana"})
        assert task is not None
        for frame in _task_frames(True):
            run.add_frame(frame)
        run.stop_requested.set()
        run.end(RunStatus.FINISHED)
        await asyncio.wait_for(task.done.wait(), 1)
        assert board.take_handed_back((APP, USER, SESSION), lambda _tool: True) is None

    asyncio.run(scenario())


def test_only_an_allowance_for_good_skips_the_products_own_reason_to_ask():
    async def scenario():
        # The product asks for lookup (say, the run read outside content). An allowance for
        # this conversation doesn't lift that; one for good does.
        def outside(_actions: list[Action], _context: object) -> Verdict:
            return Verdict("ask", "the run read outside content")

        cases = (
            (ApprovalSettings(), False),
            (ApprovalSettings(allowed_here=frozenset({Allowance("lookup")})), False),
            (ApprovalSettings(allowed=frozenset({"lookup"})), True),
        )
        for settings, runs in cases:
            probe = Probe([("lookup", {})], _gate(hand_back=False, settings=settings, asks_also=outside))
            await probe.start()
            events = await probe.turn(_say("Look it up."))
            assert (probe.ran == [("lookup", {})]) is runs
            assert len(_cards(events)) == (0 if runs else 1)

    asyncio.run(scenario())
