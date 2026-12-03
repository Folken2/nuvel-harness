"""The task tools' guarantees (docs/tools.md, "Background tasks"), against a stand-in board."""

import asyncio
from types import SimpleNamespace

import pytest

from harness import wire_names
from harness.runs.run_scope import RunScope, reset_run_scope, set_run_scope
from harness.runs.tasks import TaskLimitReached, TaskNotStarted, TaskRunLimitReached
from harness.tools import NotInTaskToolset, TaskToolLimits, TaskToolset, task_tools
from harness.tools.tasks import NO_RUN, WAITING_TOOLS


class State(dict):
    def to_dict(self) -> dict:
        return dict(self)


class Task:
    def __init__(self, task_id: str) -> None:
        self.id = task_id
        self.run = SimpleNamespace(started_at=123.0)
        self.status = "running"

    def view(self) -> dict:
        return {"task_id": self.id, "status": self.status}


class Board:
    """The board as a run's tools reach it; ``refuse`` makes start raise."""

    def __init__(self, refuse: Exception | None = None) -> None:
        self.refuse = refuse
        self.tasks: dict[tuple, Task] = {}
        self.started: list[tuple] = []
        self.waited: list[tuple] = []

    async def start(self, parent, description, prompt, state):
        if self.refuse:
            raise self.refuse
        self.started.append((parent, description, prompt, state))
        task = Task(f"t{len(self.started)}")
        self.tasks[(parent, task.id)] = task
        return task

    def get(self, parent, task_id):
        return self.tasks.get((parent, task_id))

    async def wait(self, tasks, timeout):
        self.waited.append(([t.id for t in tasks], timeout))

    def take_handed_back(self, parent, can_raise):
        return None


LIMITS = TaskToolLimits(enabled=lambda: True, max_running=lambda: 3, max_per_turn=lambda: 5,
                        wait_max_seconds=lambda: 30.0)
START, CHECK, WAIT = task_tools(LIMITS)
CONTEXT = SimpleNamespace(state=State(topic="x"))


def _in_run(board: Board, key: str = "conversation-1"):
    async def call(tool, *args, **kwargs):
        token = set_run_scope(RunScope(key=key, tasks=board))
        try:
            result = tool(*args, **kwargs)
            return await result if asyncio.iscoroutine(result) else result
        finally:
            reset_run_scope(token)

    return call


def test_outside_a_run_every_tool_answers_with_an_error_and_starts_nothing():
    assert asyncio.run(START("Research", "Look it up.", CONTEXT)) == NO_RUN
    assert CHECK("t1") == NO_RUN
    assert asyncio.run(WAIT(["t1"])) == NO_RUN


def test_a_task_starts_in_its_conversation_with_the_runs_state():
    board = Board()
    call = _in_run(board)

    answer = asyncio.run(call(START, "  Research   competitor pricing ", "  Look it up.  ", CONTEXT))

    assert answer == {"task_id": "t1", "status": "running", "started_at": 123.0}
    assert board.started == [("conversation-1", "Research competitor pricing", "Look it up.", {"topic": "x"})]


def test_a_task_belongs_to_the_conversation_that_started_it():
    board = Board()
    asyncio.run(_in_run(board, "conversation-1")(START, "Research", "Look it up.", CONTEXT))

    assert asyncio.run(_in_run(board, "conversation-1")(CHECK, "t1")) == {"task_id": "t1", "status": "running"}
    assert "error" in asyncio.run(_in_run(board, "conversation-2")(CHECK, "t1"))


@pytest.mark.parametrize(
    ("description", "prompt", "words"),
    [
        ("", "Look it up.", "description of 1 to 80"),
        ("x" * 81, "Look it up.", "description of 1 to 80"),
        ("Research", "   ", "prompt of 1 to 20000"),
        ("Research", "x" * 20_001, "prompt of 1 to 20000"),
    ],
)
def test_inputs_are_checked_with_words_the_model_can_act_on(description, prompt, words):
    board = Board()

    answer = asyncio.run(_in_run(board)(START, description, prompt, CONTEXT))

    assert words in answer["error"] and board.started == []


@pytest.mark.parametrize(
    ("refusal", "words"),
    [
        (TaskLimitReached(), "already has 3 tasks running"),
        (TaskRunLimitReached(), "already started 5 tasks"),
        (TaskNotStarted("no model"), "The task didn't start: no model"),
    ],
)
def test_the_boards_refusals_are_worded_with_the_limits(refusal, words):
    answer = asyncio.run(_in_run(Board(refuse=refusal))(START, "Research", "Look it up.", CONTEXT))

    assert words in answer["error"]


def test_a_wait_is_cut_to_the_services_limit_and_names_unknown_ids():
    board = Board()
    call = _in_run(board)
    asyncio.run(call(START, "Research", "Look it up.", CONTEXT))

    answer = asyncio.run(call(WAIT, ["t1", "t9"], timeout_seconds=600))

    assert board.waited == [(["t1"], 30.0)]
    assert answer["tasks"] == [{"task_id": "t1", "status": "running"},
                               {"task_id": "t9", "error": "No task with that id here."}]


def test_tasks_dont_start_tasks():
    plain = SimpleNamespace(state={})
    task_run = SimpleNamespace(state={wire_names.TASK_MARK: True})
    ask = SimpleNamespace(name="ask_person")

    async def scenario():
        on = TaskToolset(LIMITS)
        off = TaskToolset(TaskToolLimits(enabled=lambda: False, max_running=lambda: 3, max_per_turn=lambda: 5,
                                         wait_max_seconds=lambda: 30.0))
        hidden = NotInTaskToolset([ask])
        return (
            [tool.name for tool in await on.get_tools(plain)],
            await on.get_tools(task_run),
            await off.get_tools(plain),
            await on.get_tools(None),
            await hidden.get_tools(plain),
            await hidden.get_tools(task_run),
        )

    listed, in_task, disabled, no_context, shown, hidden = asyncio.run(scenario())

    assert listed == ["start_task", "check_task", "wait_for_tasks"]
    assert in_task == disabled == no_context == hidden == []
    assert shown == [SimpleNamespace(name="ask_person")]
    assert WAITING_TOOLS == {"check_task", "wait_for_tasks"}
