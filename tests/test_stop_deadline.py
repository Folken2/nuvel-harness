"""A Stop ends the run within a deadline, whatever the step in hand does (runs/driver.py).

The apps here are plain ASGI callables standing in for the agent framework: the driver
only knows that it awaits one and tells it of a Stop with a disconnect.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from harness.runs.driver import RunStart, drive_run
from harness.runs.registry import RunRegistry, RunStatus

KEY = ("app", "u1", "s1")
Receive = Callable[[], Awaitable[dict[str, Any]]]
Send = Callable[[dict[str, Any]], Awaitable[None]]

_OK = {"type": "http.response.start", "status": 200, "headers": []}


def _frame(text: str) -> dict[str, Any]:
    return {"type": "http.response.body", "body": f"data: {text}\n\n".encode(), "more_body": True}


async def _stops_when_told(scope: dict[str, Any], receive: Receive, send: Send) -> None:
    await receive()
    await send(_OK)
    await send(_frame("working"))
    await receive()  # the disconnect a Stop sends


async def _never_lets_go(scope: dict[str, Any], receive: Receive, send: Send) -> None:
    """A step that waits on something that never comes, and never looks at the Stop."""
    await receive()
    await send(_OK)
    await send(_frame("working"))
    await asyncio.Event().wait()


def _swallows_the_cancel(woke: asyncio.Event) -> Callable[..., Awaitable[None]]:
    async def app(scope: dict[str, Any], receive: Receive, send: Send) -> None:
        await receive()
        await send(_OK)
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            pass
        # Carries on after its cancel, as code that catches everything does.
        await woke.wait()
        await send(_frame("after the run ended"))

    return app


async def _driven(app: Callable[..., Awaitable[None]], registry: RunRegistry, **deadlines: float):
    run = registry.reserve(KEY)
    registry.begin(KEY, run.id)
    start = RunStart()
    driving = asyncio.create_task(drive_run(app, run, b"{}", [], start, **deadlines))
    await start.answered.wait()
    return run, driving


def test_a_run_that_stops_when_told_is_not_cancelled():
    async def go() -> None:
        registry = RunRegistry()
        run, driving = await _driven(_stops_when_told, registry, stop_deadline_seconds=5)
        registry.stop(KEY)
        await asyncio.wait_for(driving, 1)
        assert run.status is RunStatus.STOPPED

    asyncio.run(go())


def test_a_step_that_never_lets_go_is_cancelled_at_the_deadline():
    async def go() -> None:
        registry = RunRegistry()
        run, driving = await _driven(_never_lets_go, registry, stop_deadline_seconds=0.2)
        registry.stop(KEY)
        # Still the run's own to end, for as long as the deadline gives it.
        await asyncio.sleep(0.05)
        assert run.status is RunStatus.RUNNING
        await asyncio.wait_for(driving, 2)
        assert run.status is RunStatus.STOPPED
        # What the deadline is for: the session takes a new run.
        registry.reserve(KEY)

    asyncio.run(go())


def test_without_a_stop_there_is_no_deadline():
    async def go() -> None:
        registry = RunRegistry()
        run, driving = await _driven(_never_lets_go, registry, stop_deadline_seconds=0.1)
        await asyncio.sleep(0.4)
        assert run.status is RunStatus.RUNNING and not driving.done()
        driving.cancel()

    asyncio.run(go())


def test_a_task_that_swallows_its_cancel_is_left_behind_and_the_run_still_ends():
    async def go() -> None:
        registry = RunRegistry()
        woke = asyncio.Event()
        run, driving = await _driven(
            _swallows_the_cancel(woke), registry, stop_deadline_seconds=0.1, cancel_deadline_seconds=0.1
        )
        registry.stop(KEY)
        await asyncio.wait_for(driving, 2)
        assert run.status is RunStatus.STOPPED
        registry.reserve(KEY)
        # What the task sends once it wakes is no part of the run that ended.
        woke.set()
        await asyncio.sleep(0.05)
        assert not any("after the run ended" in frame for frame in run.frames)

    asyncio.run(go())


def test_a_run_that_ends_by_itself_ends_as_it_did():
    async def answers(scope: dict[str, Any], receive: Receive, send: Send) -> None:
        await receive()
        await send(_OK)
        await send(_frame("done"))

    async def breaks(scope: dict[str, Any], receive: Receive, send: Send) -> None:
        await receive()
        await send(_OK)
        raise RuntimeError("outside the framework's own handling")

    async def go() -> None:
        for app, status in ((answers, RunStatus.FINISHED), (breaks, RunStatus.FAILED)):
            registry = RunRegistry()
            run, driving = await _driven(app, registry)
            await asyncio.wait_for(driving, 1)
            assert run.status is status

    asyncio.run(go())
