"""Drives ADK's own /run_sse in-process, with this module in place of the client.

Everything about a run stays ADK's: request parsing, the session check, event
formatting. The one thing that changes is who's on the other end of the connection.
A person leaving no longer disconnects it; only a Stop does, through the same
http.disconnect a dropped client would send, so a Stop takes ADK's usual path.

That path is ADK unwinding whatever step is in hand, which nothing bounds: a step that
doesn't let go (a close that waits on a dead connection, code that swallows the cancel)
would leave the run live, and its session refusing every new run until a restart. So a
Stop has a deadline: past it the run's task is cancelled, and past a second, shorter one
the run ends as stopped whatever the task does.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence

from .model_streams import closing_model_streams
from .registry import Run, RunStatus
from .split_events import SplitEvents
from .steering import reset_current_inbox, set_current_inbox
from .usage_frames import reset_frame_sink, set_frame_sink

logger = logging.getLogger(__name__)

ASGIApp = Callable[..., Awaitable[None]]
RUN_PATH = "/run_sse"
# What the refusal keeps of a failed start, for the web app's log.
DETAIL_CHARS = 300
# How long a stopped run has to unwind by itself. ADK's own way out takes well under a
# second; this is for the step that never comes back.
STOP_DEADLINE_SECONDS = 30.0
# And how long its task then has to end once cancelled, before the run ends without it.
CANCEL_DEADLINE_SECONDS = 5.0

# A task left behind by a run that ended without it: held, or it could be collected.
_left_behind: set[asyncio.Task[None]] = set()


class RunStart:
    """What /run_sse answered, known before any event: the caller reports it as is."""

    def __init__(self) -> None:
        self.answered = asyncio.Event()
        self.status = 0
        self.detail = b""

    def answer(self, status: int) -> None:
        self.status = status
        self.answered.set()


async def drive_run(
    app: ASGIApp,
    run: Run,
    body: bytes,
    headers: Sequence[tuple[bytes, bytes]],
    start: RunStart,
    *,
    stop_deadline_seconds: float = STOP_DEADLINE_SECONDS,
    cancel_deadline_seconds: float = CANCEL_DEADLINE_SECONDS,
) -> None:
    """Runs to the end whoever is watching. Never raises: the run's status says how."""
    buffered = ""
    refused = False
    body_sent = False
    # /run_sse sends some events in two halves; the model call is on the first only.
    split = SplitEvents()

    async def receive() -> dict:
        nonlocal body_sent
        if not body_sent:
            body_sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        await run.stop_requested.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        nonlocal buffered, refused
        if message["type"] == "http.response.start":
            refused = message["status"] != 200
            if not refused:
                start.answer(message["status"])
            else:
                start.status = message["status"]
            return
        if message["type"] != "http.response.body" or not run.status.active:
            # Nothing is added to a run that has ended: a task left behind may still send.
            return
        chunk = message.get("body", b"")
        if refused:
            start.detail = (start.detail + chunk)[:DETAIL_CHARS]
            if not message.get("more_body", False):
                start.answered.set()
            return
        buffered += chunk.decode("utf-8", errors="replace").replace("\r\n", "\n")
        while "\n\n" in buffered:
            frame, buffered = buffered.split("\n\n", 1)
            if frame:
                run.add_frame(f"{split.frame(frame)}\n\n")

    scope = {
        "type": "http",
        # 2.3 is what makes a streaming response listen for the disconnect above,
        # as it does under uvicorn.
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": RUN_PATH,
        "raw_path": RUN_PATH.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [
            *headers,
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": None,
        "server": None,
    }
    # The plugin that lets the person's messages in finds this run's inbox here.
    inbox_token = set_current_inbox(run.inbox)
    # And the ledger says here when a call's usage is in (./usage_frames.py).
    sink_token = set_frame_sink(run.add_frame)

    async def work() -> None:
        # ADK leaves a stopped run's model call streaming to its end: closed here.
        async with closing_model_streams():
            await app(scope, receive, send)

    # A task of its own, so a Stop's deadline can end it. It copies this context, so the
    # run's inbox and frame sink above are its own too.
    working = asyncio.create_task(work())
    try:
        if not await _done_or_overdue(working, run, stop_deadline_seconds, cancel_deadline_seconds):
            # Still not back from its cancel: the session is freed without it.
            _left_behind.add(working)
            working.add_done_callback(_forget_left_behind)
            run.end(RunStatus.STOPPED)
            return
        if working.cancelled():
            # Stopped when a Stop asked for it (``Run.end`` says so); anything else that
            # cancels the task is the service going down.
            run.end(RunStatus.FAILED)
            return
        working.result()
        run.end(RunStatus.FAILED if refused else RunStatus.FINISHED)
    except asyncio.CancelledError:
        # The service is shutting down. Not swallowed, or shutdown would wait on it.
        working.cancel()
        run.end(RunStatus.FAILED)
        raise
    except Exception:
        logger.exception("run %s failed outside ADK's own handling", run.id)
        run.end(RunStatus.FAILED)
    finally:
        reset_frame_sink(sink_token)
        reset_current_inbox(inbox_token)
        start.answered.set()


def _forget_left_behind(task: asyncio.Task[None]) -> None:
    _left_behind.discard(task)
    if not task.cancelled():
        # Read, so an error it ended with isn't reported as never retrieved.
        task.exception()


async def _done_or_overdue(
    working: asyncio.Task[None], run: Run, stop_deadline: float, cancel_deadline: float
) -> bool:
    """Waits for the run's task, giving it the deadlines once a Stop was asked. Whether
    the task has ended: False only when even a cancel didn't end it in time."""
    stopping = asyncio.create_task(run.stop_requested.wait())
    try:
        await asyncio.wait({working, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if working.done():
            return True
        await asyncio.wait({working}, timeout=stop_deadline)
        if working.done():
            return True
        logger.warning("run %s didn't stop in %gs; cancelling it", run.id, stop_deadline)
        working.cancel()
        await asyncio.wait({working}, timeout=cancel_deadline)
        if not working.done():
            logger.error("run %s didn't end when cancelled; ending it as stopped without its task", run.id)
        return working.done()
    finally:
        stopping.cancel()
