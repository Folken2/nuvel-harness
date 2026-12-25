"""Each conversation's tables: in this process's memory, and kept as its files.

A query needs the tables at hand, so the latest conversations' databases stay in memory.
A conversation that keeps files (``files/conversation_files.py``) also has each table
saved as one, under the layout's tool results, with its name in session state: after a
restart, or on another process, the tables are read back from there. In a run that keeps
none they last as long as the process remembers them, and the model is told to collect
again when they are gone.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import OrderedDict
from typing import Any, Optional

from google.adk.tools.tool_context import ToolContext
from google.genai import types

from ..files.conversation_files import keeps_files
from ..files.layout import layout
from ..runs.registry import TASK_SESSION_MARK
from .database import Database, Table

logger = logging.getLogger(__name__)

# One session state key per table, so two collected in one step don't overwrite each other.
STATE_PREFIX = "agent_table:"


def _file_of(name: str) -> str:
    return layout().reading_of(layout().tool_result(f"table-{name}.json"))


class TableStore:
    def __init__(self, conversations: int, max_rows: int) -> None:
        self._kept: OrderedDict[tuple[str, str, str], Database] = OrderedDict()
        self._reading: dict[tuple[str, str, str], asyncio.Lock] = {}
        self._conversations, self._max_rows = conversations, max_rows

    async def of(self, context: ToolContext) -> Database:
        """This conversation's database, with the tables it saved read back."""
        session = context.session
        key = (session.app_name, session.user_id, session.id)
        async with self._reading.setdefault(key, asyncio.Lock()):
            database = self._kept.get(key)
            if database is None:
                database = Database()
                await self._read_back(context, database)
                self._kept[key] = database
            self._kept.move_to_end(key)
        while len(self._kept) > self._conversations:
            oldest, _ = self._kept.popitem(last=False)
            # Not closed here: a query of its own may be running. It goes with its last user.
            self._reading.pop(oldest, None)
        return database

    def forget(self, app_name: str, user_id: str, session_id: Optional[str]) -> None:
        def covered(key: tuple[str, str, str]) -> bool:
            # A conversation's background tasks have sessions named after it.
            mine = session_id is None or key[2] == session_id or key[2].startswith(f"{session_id}{TASK_SESSION_MARK}")
            return key[:2] == (app_name, user_id) and mine

        for key in [key for key in self._kept if covered(key)]:
            # Not closed here either: it goes with its last user.
            del self._kept[key]
            self._reading.pop(key, None)

    async def put(self, context: ToolContext, name: str, rows: list[dict[str, Any]]) -> Table:
        """Adds a table. Raises ``ValueError`` when the conversation holds too many records."""
        database = await self.of(context)
        others = database.rows - len(database.tables[name].rows if name in database.tables else ())
        if others + len(rows) > self._max_rows:
            raise ValueError(f"This conversation's tables would pass {self._max_rows:,} records. Collect with narrower filters.")
        table = await asyncio.to_thread(Table, name, rows)
        await asyncio.to_thread(database.put, table)
        if keeps_files(context.state):
            try:
                text = await asyncio.to_thread(json.dumps, table.rows, ensure_ascii=False, default=str)
                await context.save_artifact(_file_of(name), types.Part(text=text))
                context.state[f"{STATE_PREFIX}{name}"] = len(rows)
            except Exception as error:  # noqa: BLE001 - the table still works from memory
                # The error's type, never its text: it can carry the records.
                logger.warning("couldn't keep the table %s: %s", name, type(error).__name__)
        return table

    @staticmethod
    async def _read_back(context: ToolContext, database: Database) -> None:
        for key in context.state.to_dict():
            if not key.startswith(STATE_PREFIX):
                continue
            name = key.removeprefix(STATE_PREFIX)
            try:
                part = await context.load_artifact(_file_of(name))
                if part is not None and part.text is not None:
                    table = await asyncio.to_thread(lambda text: Table(name, json.loads(text)), part.text)
                    await asyncio.to_thread(database.put, table)
            except Exception as error:  # noqa: BLE001 - the model is told the table isn't there
                logger.warning("couldn't read back the table %s: %s", name, type(error).__name__)
