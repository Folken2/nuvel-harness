"""``collect_records`` and ``query_records``: work over a tool's whole list, outside the prompt.

A question about a list ("how much is overdue in total?") makes a model page through it
and add it up in its head. Every page stays in the prompt for the rest of the
conversation, and the adding up is where models slip, small ones first. With these two
the pages never reach the prompt: ``collect_records`` calls the list tool to its last page
and keeps the records as a table, answering with its columns; ``query_records`` runs a
SELECT over the tables. The arithmetic, the joins and the counting are SQLite's.

A collection calls the source tool itself, so those calls pass none of the app's plugins:
no approval, no ledger entry, no loop guard. ``may_collect`` is the product's answer to
which calls that is right for, and nothing is collected without it. It should say yes to
calls that only read.
"""

from __future__ import annotations

import asyncio
import json
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Optional, Union

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext

from ..tools.described import DescribedTool
from ..tools.gateway.declarations import schema_of
from .collect import CollectLimits, Collected, Collector, ToolFailed
from .database import QueryRefused, Table, table_name
from .records import NotRecords, Row, paging_of
from .store import TableStore

_RUNS_KEPT = 64
_NAMES_SHOWN = 40

# (the tool, the arguments of one call) -> whether that call may be made unasked.
MayCollect = Callable[[BaseTool, Mapping[str, Any]], bool]
# (a name the model gave, the call's context) -> the tool by that name, or None.
FindTool = Callable[[str, ToolContext], Awaitable[Optional[BaseTool]]]


@dataclass(frozen=True)
class TableSettings:
    collect: CollectLimits = CollectLimits()
    # What one query may answer with, and how long it may run.
    max_answer_rows: int = 200
    max_answer_chars: int = 20_000
    max_query_seconds: float = 5
    # What a process keeps at hand: conversations, and records in one conversation.
    conversations: int = 64
    max_records: int = 200_000


class TableToolset(BaseToolset):
    """The two tools, over the tools of ``sources`` that ``may_collect`` lets them call.

    ``sources`` are the agent's own toolsets and tools, the same objects it is given; a
    toolset behind the tool gateway is given here unwrapped, so its lists can be collected
    without being loaded first.

    ``find_tool`` is for tools no toolset lists, such as the ones a router runs by a name in
    its arguments. It is asked for a name the sources don't have, once per collection, and
    answers with a tool that has that tool's own parameters. ``may_collect`` is asked about
    it like any other."""

    def __init__(
        self,
        sources: Sequence[Union[BaseToolset, BaseTool]],
        may_collect: MayCollect,
        settings: TableSettings = TableSettings(),
        find_tool: Optional[FindTool] = None,
    ) -> None:
        super().__init__()
        self._sources = tuple(sources)
        self._may_collect = may_collect
        self._settings = settings
        self._find_tool = find_tool
        self._store = TableStore(settings.conversations, settings.max_records)
        self._listed: OrderedDict[str, dict[str, BaseTool]] = OrderedDict()
        self._tools: list[BaseTool] = [DescribedTool(self.collect_records), DescribedTool(self.query_records)]

    async def get_tools(self, readonly_context: Optional[ReadonlyContext] = None) -> list[BaseTool]:
        return list(self._tools)

    def forget(self, app_name: str, user_id: str, session_id: Optional[str] = None) -> None:
        """Drops the tables this process holds for a conversation, or for all of a person's.

        For when they are erased. What was saved as conversation files goes with those."""
        self._store.forget(app_name, user_id, session_id)

    async def _source_tools(self, context: ToolContext) -> dict[str, BaseTool]:
        """The source tools by name, listed once per run."""
        run = context.invocation_id
        if run not in self._listed:
            found: dict[str, BaseTool] = {}
            for source in self._sources:
                listed = [source] if isinstance(source, BaseTool) else await source.get_tools_with_prefix(context)
                found.update({tool.name: tool for tool in listed})
            self._listed[run] = found
            while len(self._listed) > _RUNS_KEPT:
                self._listed.popitem(last=False)
        return self._listed[run]

    async def collect_records(
        self,
        tool: str,
        table: str,
        tool_context: ToolContext,
        arguments: Optional[dict[str, Any]] = None,
        for_each: Optional[str] = None,
    ) -> dict[str, Any]:
        """Calls a list tool through all its pages and keeps every record as a table for query_records.

        Use it whenever an answer depends on a whole list: counting, adding up, ranking,
        comparing or matching records, or finding the ones that meet a rule. A spreadsheet's
        rows are records too, named by its header row. The records don't come back here, only
        the table's columns and size, so a list of thousands costs little.
        It takes any tool that only reads, listed under "Tools to load" or not, without loading
        it first. Collect the lists you need in one step, side by side.

        Args:
            tool: The list tool's exact name.
            table: A short name for the table, such as invoices.
            arguments: The tool's own arguments, such as its filters. Leave out the page: every page is read. Leave this out to collect the whole list.
            for_each: A SELECT over tables collected before. The tool is called once per row, with the row's columns as arguments (name them with AS); each record gets those columns as arg_<name>.
        """
        found = (await self._source_tools(tool_context)).get(tool)
        if found is None and self._find_tool is not None:
            found = await self._find_tool(tool, tool_context)
        if found is None:
            return {"error": f"There is no tool {tool!r} to collect from. Use the exact name of a tool that lists records."}
        schema = _schema_of(found)
        given = dict(arguments or {})
        each: list[Row] = [{}]
        if for_each:
            try:
                each = await self._rows_for_each(for_each, tool_context)
            except QueryRefused as refused:
                return {"error": f"for_each: {refused}", "tables": await self._columns(tool_context)}
        properties = schema.get("properties") or {}
        unknown = sorted({name for own in ({**given, **row} for row in each[:1]) for name in own} - set(properties))
        if unknown and properties:
            return {"error": f"{tool} has no argument {', '.join(map(repr, unknown))}.", "parameters": schema}
        calls = [{**given, **row} for row in each]
        if not all(self._may_collect(found, call) for call in calls):
            return {"error": f"{tool} can't be collected from, since it may change something. Call it directly."}
        try:
            collected = await self._collected(found, schema, calls, each, tool_context)
        except ToolFailed as failed:
            return {"error": f"{tool} answered with an error: {failed}", "parameters": schema}
        except NotRecords as refused:
            return {"error": str(refused)}
        try:
            kept = await self._store.put(tool_context, table_name(table), collected.rows)
        except ValueError as refused:
            return {"error": str(refused)}
        return _said(kept, collected)

    async def _rows_for_each(self, sql: str, context: ToolContext) -> list[Row]:
        database, most = await self._store.of(context), self._settings.collect.max_calls
        names, rows, more = await asyncio.to_thread(database.query, sql, max_rows=most, seconds=self._settings.max_query_seconds)
        if more:
            raise QueryRefused(f"it gives more than {most} rows, and the tool is called once for each. Filter it, or collect the whole list instead.")
        return [dict(zip(names, row)) for row in rows]

    async def _collected(
        self, tool: BaseTool, schema: Mapping[str, Any], calls: list[dict[str, Any]], each: list[Row], context: ToolContext
    ) -> Collected:
        async def call(arguments: dict[str, Any]) -> Any:
            return await tool.run_async(args=arguments, tool_context=context)

        collector = Collector(call, paging_of(schema), self._settings.collect)
        lists = await asyncio.gather(*(collector.all_of(arguments) for arguments in calls))
        whole = Collected()
        for own, row in zip(lists, each):
            marks = {f"arg_{name}": value for name, value in row.items()}
            whole.rows += [{**marks, **record} for record in own.rows] if marks else own.rows
            whole.where = whole.where or own.where
            whole.calls += own.calls
            whole.cut = whole.cut or own.cut
            whole.notes = whole.notes or own.notes
        return whole

    async def query_records(self, sql: str, tool_context: ToolContext) -> dict[str, Any]:
        """Runs one SQLite SELECT over the tables collect_records made, and returns its rows.

        Let the query do the work: totals, counts, joins, date arithmetic and rules belong in
        SQL, never in your head. Dates are ISO text, so date(...) and julianday(...) work on
        them. Prefer one query that gives the final figures over listing rows to look through.

        Args:
            sql: The SELECT statement. WITH is fine.
        """
        settings = self._settings
        database = await self._store.of(tool_context)
        if not database.tables:
            return {"error": "No tables yet. Make them with collect_records first."}
        try:
            names, rows, more = await asyncio.to_thread(database.query, sql, max_rows=settings.max_answer_rows, seconds=settings.max_query_seconds)
        except QueryRefused as refused:
            return {"error": str(refused), "tables": await self._columns(tool_context)}
        shown, size = [], 0
        for row in rows:
            size += len(json.dumps(row, ensure_ascii=False))
            if size > settings.max_answer_chars:
                more = True
                break
            shown.append(row)
        answer: dict[str, Any] = {"columns": names, "rows": shown}
        if more:
            answer["note"] = f"Only the first {len(shown)} rows are shown; there are more. Add up or filter in the query instead."
        return answer

    async def _columns(self, context: ToolContext) -> dict[str, list[str]]:
        return {name: table.columns for name, table in (await self._store.of(context)).tables.items()}


def _schema_of(tool: BaseTool) -> dict[str, Any]:
    parameters = schema_of(tool).get("parameters")
    return parameters if isinstance(parameters, dict) else {}


def _said(table: Table, collected: Collected) -> dict[str, Any]:
    answer: dict[str, Any] = {"table": table.name, "records": len(table.rows), "whole_list": collected.cut is None}
    if collected.cut is not None:
        answer["not_whole_because"] = collected.cut
    if collected.where:
        answer["read_from"] = collected.where
    if collected.notes:
        answer["check"] = list(collected.notes)
    answer["columns"] = table.described()
    return answer
