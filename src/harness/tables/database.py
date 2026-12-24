"""Collected records as SQLite tables a model can only read.

A query runs in a database that lives in memory and holds nothing but the conversation's
collected records. It may select: SQLite's authorizer refuses every other statement, and
attaching a file or loading an extension with them. A query is stopped at its time limit,
and no value it builds can grow past a size.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections.abc import Sequence
from typing import Any, Optional

from .records import Row

_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}
_REFUSED_FUNCTIONS = {"load_extension"}
_LONGEST_VALUE = 10_000_000
# How many virtual-machine steps pass between two looks at the clock.
_STEPS = 10_000
# A column of text with at most this many different values has them listed.
_FEW_VALUES = 12
_SHORT_VALUE = 40
_SHORT_LIST = 120


class QueryRefused(ValueError):
    """The query couldn't run; the message says why, for the model."""


def table_name(wanted: str) -> str:
    """A name SQL needs no quotes for."""
    name = re.sub(r"\W+", "_", wanted.strip().lower(), flags=re.ASCII).strip("_") or "records"
    return f"t_{name}" if name[0].isdigit() or name.upper() in _KEYWORDS else name


_KEYWORDS = frozenset("ALL AND AS BY CASE CHECK CREATE DEFAULT DELETE DROP ELSE EXISTS FROM GROUP IN INDEX INTO IS JOIN LIMIT NOT NULL ON OR ORDER SELECT SET TABLE THEN TO TRANSACTION UNION UPDATE USING VALUES WHEN WHERE WITH".split())


def flat(row: Row) -> Row:
    """A record as one row: an object's fields as ``object_field``, a list as JSON text."""
    out: Row = {}

    def put(prefix: str, value: Any) -> None:
        if isinstance(value, dict) and value:
            for key, inner in value.items():
                put(f"{prefix}_{key}" if prefix else str(key), inner)
            return
        name = re.sub(r"\W+", "_", prefix).strip("_") or "value"
        taken = {key.lower() for key in out}
        while name.lower() in taken:
            name += "_"
        out[name] = json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (list, dict)) else value

    put("", row)
    return out


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _kind(values: list[Any]) -> str:
    kinds = {type(value) for value in values}
    if not kinds:
        return "empty"
    if kinds == {bool}:
        return "true/false as 1/0"
    if kinds <= {int, bool}:
        return "integer"
    if kinds <= {int, float, bool}:
        return "number"
    return "text"


class Table:
    """Collected records with their columns worked out."""

    def __init__(self, name: str, rows: Sequence[Row]) -> None:
        self.name = name
        self.rows = [flat(row) for row in rows]
        # SQLite reads column names without their case, so two that differ only there are one.
        found: dict[str, str] = {}
        for row in self.rows:
            for key in row:
                found.setdefault(key.lower(), key)
        self.columns = list(found.values())

    def _values(self, column: str) -> list[Any]:
        return [value for value in (_cell(row, column) for row in self.rows) if value is not None]

    def described(self) -> dict[str, str]:
        """Each column's kind, with its values when there are few, or its range for a date."""
        out = {}
        for column in self.columns:
            values = self._values(column)
            kind = _kind(values)
            if kind == "text":
                different = sorted({str(value) for value in values})
                if values and all(isinstance(value, str) and value[:1] == "[" for value in values):
                    kind = f"JSON list, for json_each, such as {values[0][:_SHORT_LIST]}"
                elif len(different) <= _FEW_VALUES and all(len(value) <= _SHORT_VALUE for value in different):
                    kind = "one of " + ", ".join(repr(value) for value in different)
                else:
                    kind = f"text, such as {different[0][:_SHORT_VALUE]!r}"
            if values and len(values) < len(self.rows):
                kind += f"; null in {len(self.rows) - len(values)}"
            out[column] = kind
        return out


def _cell(row: Row, column: str) -> Any:
    if column in row:
        return row[column]
    lowered = column.lower()
    return next((value for key, value in row.items() if key.lower() == lowered), None)


def _stored(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int) and not -(2**63) <= value < 2**63:
        return str(value)
    return value if value is None or isinstance(value, (int, float, str)) else str(value)


def _allow(action: int, first: Optional[str], second: Optional[str], *_: Any) -> int:
    if action == sqlite3.SQLITE_FUNCTION and (second or "").lower() in _REFUSED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


class Database:
    """One conversation's tables. Safe to use from any thread, one query at a time."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._connection = sqlite3.connect(":memory:", check_same_thread=False, isolation_level=None)
        self._connection.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, _LONGEST_VALUE)
        self.tables: dict[str, Table] = {}

    @property
    def rows(self) -> int:
        return sum(len(table.rows) for table in self.tables.values())

    def put(self, table: Table) -> None:
        """Adds the table, in place of one with its name."""
        columns = table.columns or ["empty"]
        with self._lock:
            self._connection.set_authorizer(None)
            self._connection.execute(f"DROP TABLE IF EXISTS {_quoted(table.name)}")
            self._connection.execute(f"CREATE TABLE {_quoted(table.name)} ({', '.join(map(_quoted, columns))})")
            self._connection.execute("BEGIN")
            self._connection.executemany(
                f"INSERT INTO {_quoted(table.name)} VALUES ({', '.join('?' * len(columns))})",
                ([_stored(_cell(row, column)) for column in columns] for row in table.rows),
            )
            self._connection.execute("COMMIT")
            self.tables[table.name] = table

    def query(self, sql: str, *, max_rows: int, seconds: float) -> tuple[list[str], list[list[Any]], bool]:
        """The columns, up to ``max_rows`` rows, and whether there were more."""
        with self._lock:
            ends = time.monotonic() + seconds
            self._connection.set_authorizer(_allow)
            self._connection.set_progress_handler(lambda: time.monotonic() > ends, _STEPS)
            try:
                cursor = self._connection.execute(sql)
                if cursor.description is None:
                    raise QueryRefused("Write one SELECT statement.")
                rows = cursor.fetchmany(max_rows + 1)
                names = [column[0] for column in cursor.description]
                cursor.close()
            except (sqlite3.Error, sqlite3.Warning) as error:
                if time.monotonic() > ends:
                    raise QueryRefused(f"The query took over {seconds:.0f} seconds and was stopped. Join on ids and filter first.") from None
                if "not authorized" in str(error) or "prohibited" in str(error):
                    raise QueryRefused("Only SELECT is allowed: the tables can be read, not changed.") from None
                raise QueryRefused(f"SQLite: {error}") from None
            finally:
                self._connection.set_progress_handler(None, 0)
        return names, [[_shown(value) for value in row] for row in rows[:max_rows]], len(rows) > max_rows

    def close(self) -> None:
        with self._lock:
            self._connection.close()


def _shown(value: Any) -> Any:
    """A sum of floats without the last digits' noise; bytes, which no record holds, named."""
    if isinstance(value, float):
        rounded = round(value, 6)
        return int(rounded) if rounded.is_integer() and abs(rounded) < 2**53 else rounded
    return f"[{len(value)} bytes]" if isinstance(value, bytes) else value
