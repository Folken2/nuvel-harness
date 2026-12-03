"""The task board: how a task's session is marked, how a resumed task is found again, and
the caps on how many run, against a stand-in service that records what it is asked."""

import asyncio
import json

from harness import wire_names
from harness.runs import RunRegistry, TaskBoard, TaskSettings
from harness.runs.registry import Run, RunKey, RunStatus
from harness.runs.task_progress import TaskProgress
from harness.runs.tasks import TaskLimitReached, TaskNotStarted, TaskRunLimitReached
from harness.tools.not_in_task import in_task

APP = "probe"
USER = "u1"
PARENT: RunKey = (APP, USER, "s1")


class Service:
    """An ASGI app that answers the board's two calls and keeps their bodies: creating a
    task's session, and its run, which goes on until ``release`` is set."""

    def __init__(self) -> None:
        self.sessions: list[dict] = []
        self.runs: list[dict] = []
        self.release = asyncio.Event()

    async def __call__(self, scope, receive, send) -> None:
        message = await receive()
        body = json.loads(message.get("body") or b"{}")
        if scope["path"].endswith("/sessions"):
            self.sessions.append(body)
            payload = b"{}"
            headers = [(b"content-type", b"application/json")]
        else:
            self.runs.append(body)
            payload = b""
            headers = [(b"content-type", b"text/event-stream")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        if not scope["path"].endswith("/sessions"):
            await self.release.wait()
        await send({"type": "http.response.body", "body": payload, "more_body": False})


def _board(service: Service, settings: TaskSettings | None = None, **caps: int) -> tuple[TaskBoard, RunRegistry]:
    registry = RunRegistry()
    board = TaskBoard(registry, max_running=caps.get("max_running", 3), max_per_run=caps.get("max_per_run"), settings=settings)
    board.bind(service)
    return board, registry


def test_a_tasks_session_is_marked_under_the_key_the_rest_of_the_harness_reads():
    async def scenario():
        service = Service()
        board, registry = _board(service)
        registry.reserve(PARENT)
        task = await board.start(PARENT, "Look it up", "Find the date", {})

        [session] = service.sessions
        [run] = service.runs
        marker = {"id": task.id, "parent": "s1", "description": "Look it up"}
        assert session["state"] == {wire_names.TASK_MARK: marker}
        assert run["stateDelta"][wire_names.TASK_MARK] == marker
        # So the task's own run is seen as one by the tools, the loop guard and the gate.
        assert in_task(run["stateDelta"])
        # And never under a temp: key, which isn't saved with the session.
        assert not any(key.startswith("temp:") for key in run["stateDelta"])
        service.release.set()

    asyncio.run(scenario())


def test_a_resumed_task_is_adopted_from_its_saved_mark():
    async def scenario():
        board, _registry = _board(Service())
        key: RunKey = (APP, USER, "s1:t1")
        state = {wire_names.TASK_MARK: {"id": "t1", "parent": "s1", "description": "Look it up"}}

        task = board.adopt_from(key, Run(id="r1"), state)

        assert task is not None and task.id == "t1" and task.parent == PARENT
        assert board.get(PARENT, "t1") is task
        # A session that isn't a task's adopts nothing.
        assert board.adopt_from((APP, USER, "s2"), Run(id="r2"), {}) is None

    asyncio.run(scenario())


def test_another_marker_key_still_works_end_to_end():
    async def scenario():
        service = Service()
        board, registry = _board(service, TaskSettings(marker_key="product_task"))
        registry.reserve(PARENT)
        task = await board.start(PARENT, "Look it up", "Find the date", {})
        assert "product_task" in service.runs[0]["stateDelta"]
        adopted = board.adopt_from((APP, USER, "s1:x"), Run(id="r9"), {"product_task": {"id": "x", "parent": "s1"}})
        assert adopted is not None and task.id != adopted.id
        service.release.set()

    asyncio.run(scenario())


def test_the_caps_hold_per_person_and_per_turn():
    async def scenario():
        service = Service()
        board, registry = _board(service, max_running=2, max_per_run=1)
        parent_run = registry.reserve(PARENT)
        await board.start(PARENT, "one", "p", {})
        # One per turn.
        try:
            await board.start(PARENT, "two", "p", {})
            raise AssertionError("a second task in one turn started")
        except TaskRunLimitReached:
            pass
        # A refused start isn't counted against the person.
        assert board.running_for(USER) == 1

        # The person's cap counts tasks still running across their conversations.
        other: RunKey = (APP, USER, "s2")
        registry.reserve(other)
        await board.start(other, "three", "p", {})
        third: RunKey = (APP, USER, "s3")
        registry.reserve(third)
        try:
            await board.start(third, "four", "p", {})
            raise AssertionError("a third running task started")
        except TaskLimitReached:
            pass

        # A parent whose turn has ended can't start one.
        parent_run.end(RunStatus.FINISHED)
        try:
            await board.start(PARENT, "late", "p", {})
            raise AssertionError("a task started after its turn ended")
        except TaskNotStarted:
            pass
        service.release.set()

    asyncio.run(scenario())


def test_the_task_frame_says_when_a_task_handed_a_call_back():
    async def scenario():
        board, _registry = _board(Service())
        task = board.adopt((APP, USER, "s1:t1"), Run(id="r1"), {"id": "t1", "parent": "s1", "description": "Tell Ana"})
        assert task is not None

        def frame() -> dict:
            line = task.frame()
            assert line.startswith("data: ") and line.endswith("\n\n")
            return json.loads(line[len("data: "):])[wire_names.TASK_FRAME]

        assert "handedBack" not in frame()
        task.progress = TaskProgress(handed_back=("send_note", {"to": "ana"}))
        assert frame()["handedBack"] == {"tool": "send_note"}
        # Only the tool's name: the call's arguments never go to a reader.
        assert "ana" not in task.frame()

    asyncio.run(scenario())
