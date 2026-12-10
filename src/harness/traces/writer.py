"""Takes finished spans from the recorder to the store, a little after they end.

Nothing here touches a run: rows are built on a thread and written from one loop beside
the service. A store that can't be reached keeps its spans waiting; anything else that
goes wrong loses those spans and says so, since a trace is never worth a person's turn.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from typing import Optional

from sqlalchemy.exc import IntegrityError, InterfaceError, OperationalError

from .recorder import Ended, Recorder
from .rows import row_of
from .store import SpanRow, TraceStore
from .versions import Version

logger = logging.getLogger(__name__)

EVERY_SECONDS = 2.0
# Long enough for a model call's cost to arrive after its span has ended.
SETTLED_SECONDS = 1.0
REMEMBERED = 50_000
UNREACHABLE = (OperationalError, InterfaceError, OSError, TimeoutError)

Conversation = tuple[str, str, str]


def _build(spans: list[Ended], text: bool) -> dict[Conversation, list[tuple[Ended, SpanRow]]]:
    """By conversation. One that can't be read is left out, not the rest with it."""
    found: dict[Conversation, list[tuple[Ended, SpanRow]]] = {}
    for ended in spans:
        try:
            row = row_of(ended, text=text)
        except Exception:  # noqa: BLE001
            logger.exception("a step of a run couldn't be read")
            continue
        if row is not None:
            owner = ended.run.owner
            found.setdefault((owner.app_name, owner.user_id, owner.conversation_id), []).append((ended, row))
    return found


class TraceWriter:
    def __init__(self, recorder: Recorder, store: TraceStore, *, text: bool) -> None:
        self._recorder = recorder
        self._store = store
        self._text = text
        self._one_at_a_time = asyncio.Lock()
        # What is stored already, so a long conversation isn't sent again at each call.
        self._texts: set[tuple[Conversation, str]] = set()
        self._versions: set[Version] = set()

    async def flush(self, settled_for: float = 0) -> None:
        async with self._one_at_a_time:
            spans = self._recorder.take(settled_for)
            if not spans:
                return
            by_conversation = await asyncio.to_thread(_build, spans, self._text)
            for conversation, built in by_conversation.items():
                try:
                    await self._write(conversation, [row for _, row in built])
                except IntegrityError:
                    logger.info("a run's trace was dropped: its conversation is gone")
                except UNREACHABLE as error:
                    logger.warning("traces wait for their store: %s", type(error).__name__)
                    self._recorder.put_back([ended for ended, _ in built])
                except Exception:  # noqa: BLE001
                    logger.exception("a run's trace was dropped")

    async def _write(self, conversation: Conversation, rows: list[SpanRow]) -> None:
        versions = [v for v in dict.fromkeys(v for r in rows for v in r.versions) if v not in self._versions]
        if versions:
            await self._store.write_versions(versions)
            self._versions.update(versions)
        texts = {
            key: body for r in rows for key, body in r.texts.items() if (conversation, key) not in self._texts
        }
        await self._store.write(rows, texts)
        if len(self._texts) > REMEMBERED:
            self._texts.clear()
        self._texts.update((conversation, key) for key in texts)

    async def erase(self, app_name: str, user_id: str, conversation_id: Optional[str]) -> None:
        # A write under way ends first, so none lands after.
        async with self._one_at_a_time:
            self._recorder.forget(app_name, user_id, conversation_id)
            self._texts.clear()
            await self._store.erase(app_name, user_id, conversation_id)

    @contextlib.asynccontextmanager
    async def running(self) -> AsyncIterator[None]:
        task = asyncio.create_task(self._loop())
        try:
            yield
        finally:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
            await self.flush()

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(EVERY_SECONDS)
            try:
                await self.flush(SETTLED_SECONDS)
            except Exception:  # noqa: BLE001
                logger.exception("writing traces failed")
