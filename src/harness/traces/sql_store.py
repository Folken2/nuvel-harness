"""Traces in Postgres: the service's session database, or one a product names.

- ``agent_spans``: a row for each run, agent turn, model call and tool call.
- ``agent_span_texts``: their text, each once for its conversation.
- ``agent_versions``: each version seen of a prompt, a skill or a tool, numbered.

By itself it makes the tables. A product that migrates its own passes ``create=False``.
"""

from __future__ import annotations

import datetime
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any, Optional

from sqlalchemy import Column, DateTime, Index, Integer, MetaData, Numeric, String, Table, TextClause, UniqueConstraint, delete, func, select, text
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine
from sqlalchemy.types import TypeEngine

from .otlp import otlp_line
from .store import SpanRow
from .versions import Version

_LOCK = text("select pg_advisory_xact_lock(hashtextextended('agent-traces', 0))")
# A statement takes 32,767 parameters, and a text can be long.
_TEXTS_A_STATEMENT = 200


class SqlTraceStore:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        create: bool = True,
        ids: type[TypeEngine[Any]] | TypeEngine[Any] = String,
        begin: Sequence[TextClause] = (),
    ) -> None:
        """``ids``: the type of the conversation's and the person's id columns.
        ``begin``: what each transaction says first, such as whom it is for."""
        self._engine = engine
        self._to_create = create
        self._begin = tuple(begin)
        self._meta = MetaData()
        self._spans = Table(
            "agent_spans",
            self._meta,
            Column("trace_id", String, primary_key=True),
            Column("span_id", String, primary_key=True),
            Column("parent_span_id", String),
            Column("app_name", String, nullable=False),
            Column("user_id", ids, nullable=False),
            Column("conversation_id", ids, nullable=False),
            Column("run_id", String, nullable=False),
            # run, agent, model, tool or other.
            Column("kind", String, nullable=False),
            Column("name", String, nullable=False),
            # A run's alone: {"prompt:assistant": hash, "tool:search": hash}.
            Column("versions", JSONB(none_as_null=True)),
            Column("model", String),
            Column("tool_name", String),
            Column("tokens_in", Integer),
            Column("tokens_out", Integer),
            Column("tokens_cached", Integer),
            Column("cost_usd", Numeric(20, 12)),
            # ok or error.
            Column("status", String, nullable=False),
            Column("error_type", String),
            Column("error_message", String),
            Column("attributes", JSONB, nullable=False),
            # {"gen_ai.input.messages": [hash, ...]}, each in agent_span_texts.
            Column("texts", JSONB, nullable=False),
            Column("started_at", DateTime(timezone=True), nullable=False),
            Column("ended_at", DateTime(timezone=True), nullable=False),
            Index("agent_spans_started_at", "started_at"),
            Index("agent_spans_conversation", "conversation_id"),
            Index("agent_spans_user", "user_id"),
        )
        self._texts = Table(
            "agent_span_texts",
            self._meta,
            Column("conversation_id", ids, primary_key=True),
            Column("user_id", ids, primary_key=True),
            Column("app_name", String, primary_key=True),
            Column("hash", String, primary_key=True),
            Column("body", String, nullable=False),
        )
        self._versions = Table(
            "agent_versions",
            self._meta,
            Column("kind", String, primary_key=True),
            Column("name", String, primary_key=True),
            Column("hash", String, primary_key=True),
            Column("number", Integer, nullable=False),
            Column("content", String),
            Column("first_seen_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
            UniqueConstraint("kind", "name", "number"),
        )

    async def _open(self, conn: AsyncConnection) -> None:
        for statement in self._begin:
            await conn.execute(statement)

    async def _ready(self) -> None:
        if not self._to_create:
            return
        async with self._engine.begin() as conn:
            await conn.execute(_LOCK)
            await conn.run_sync(self._meta.create_all)
        self._to_create = False

    async def write(self, rows: Sequence[SpanRow], texts: Mapping[str, str]) -> None:
        await self._ready()
        whose = {name: rows[0].span[name] for name in ("app_name", "user_id", "conversation_id")}
        items = [{**whose, "hash": key, "body": body} for key, body in texts.items()]
        async with self._engine.begin() as conn:
            await self._open(conn)
            for start in range(0, len(items), _TEXTS_A_STATEMENT):
                await conn.execute(
                    insert(self._texts).values(items[start : start + _TEXTS_A_STATEMENT]).on_conflict_do_nothing()
                )
            await conn.execute(insert(self._spans).on_conflict_do_nothing(), [row.span for row in rows])

    async def write_versions(self, versions: Sequence[Version]) -> None:
        """Numbers each new version of a thing after its last."""
        await self._ready()
        table = self._versions
        async with self._engine.begin() as conn:
            await self._open(conn)
            await conn.execute(_LOCK)
            for version in versions:
                same = (table.c.kind == version.kind) & (table.c.name == version.name)
                last = select(func.coalesce(func.max(table.c.number), 0) + 1).where(same).scalar_subquery()
                await conn.execute(
                    insert(table)
                    .values(
                        kind=version.kind,
                        name=version.name,
                        hash=version.hash,
                        content=version.content,
                        number=last,
                    )
                    .on_conflict_do_nothing(index_elements=["kind", "name", "hash"])
                )

    async def erase(self, app_name: str, user_id: str, conversation_id: Optional[str]) -> None:
        await self._ready()
        async with self._engine.begin() as conn:
            await self._open(conn)
            for table in (self._spans, self._texts):
                where = (table.c.app_name == app_name) & (table.c.user_id == user_id)
                if conversation_id is not None:
                    where &= table.c.conversation_id == conversation_id
                await conn.execute(delete(table).where(where))

    async def lines(self, since: datetime.datetime, until: datetime.datetime) -> AsyncIterator[str]:
        """The traces that started in a period, oldest first, as OpenTelemetry JSON: one
        trace a line, which ``send`` takes."""
        await self._ready()
        spans, texts = self._spans, self._texts
        started = func.min(spans.c.started_at)
        async with self._engine.connect() as conn:
            await self._open(conn)
            found = select(spans.c.trace_id).group_by(spans.c.trace_id).order_by(started)
            found = found.having((started >= since) & (started < until))
            for (trace_id,) in (await conn.execute(found)).all():
                mine = select(spans).where(spans.c.trace_id == trace_id).order_by(spans.c.started_at)
                rows = [dict(row) for row in (await conn.execute(mine)).mappings()]
                if not rows:
                    continue
                hashes = {h for row in rows for value in row["texts"].values() for h in ([value] if isinstance(value, str) else value)}
                where = texts.c.hash.in_(hashes)
                for name in ("app_name", "user_id", "conversation_id"):
                    where &= texts.c[name] == rows[0][name]
                bodies = (await conn.execute(select(texts.c.hash, texts.c.body).where(where))).all()
                yield otlp_line(rows, {h: body for h, body in bodies})
