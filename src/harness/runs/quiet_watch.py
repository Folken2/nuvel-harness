"""Says in the log when a run has produced nothing for a long time.

A run that is stuck looks like one at work: the service answers its health check and the
session reads as running, for as long as the process lives. Its last frame is the only
thing that tells the two apart. Nothing here ends such a run, since a long tool and a
slow model are quiet too: it is named once, when it crosses the line, so an alert on the
log fires once for it. How long is too long is the product's to say.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from .registry import RunRegistry

logger = logging.getLogger(__name__)

CHECK_EVERY_SECONDS = 60.0


def note_quiet_runs(
    registry: RunRegistry, after_seconds: float, told: set[str], now: float | None = None
) -> set[str]:
    """One look: logs each run quiet for ``after_seconds`` that isn't in ``told``, and
    returns the ids of the runs that are quiet now, to hand back at the next look."""
    quiet = registry.quiet_runs(after_seconds, now)
    for run, seconds in quiet:
        if run.id not in told:
            logger.warning("run %s has produced nothing for %d s", run.id, seconds)
    return {run.id for run, _ in quiet}


@contextlib.asynccontextmanager
async def watching_quiet_runs(
    registry: RunRegistry, after_seconds: float, every_seconds: float = CHECK_EVERY_SECONDS
) -> AsyncIterator[None]:
    """Looks every ``every_seconds`` for as long as the block runs."""

    async def watch() -> None:
        told: set[str] = set()
        while True:
            await asyncio.sleep(every_seconds)
            told = note_quiet_runs(registry, after_seconds, told)

    task = asyncio.create_task(watch())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
