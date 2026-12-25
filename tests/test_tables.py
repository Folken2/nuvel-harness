"""Tables: a list tool read to its last page whatever way it pages, kept out of the prompt,
and queried by SQL that can only read. Through a real ADK run where it matters."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, AsyncGenerator, ClassVar, Optional

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import BaseTool, FunctionTool, ToolContext
from google.genai import types

from harness.files import FilesRule, set_rule
from harness.files import conversation_files
from harness.runs.registry import TASK_SESSION_MARK
from harness.tables import CollectLimits, TableSettings, TableToolset
from harness.tables.collect import Collected, Collector, ToolFailed
from harness.tables.database import Database, QueryRefused, Table, table_name
from harness.tables.records import NotRecords, page_of, paging_of

ROWS = [{"id": f"R-{index}", "amount": index + 0.1, "open": index % 2 == 0} for index in range(23)]


def _schema(*names: str, **own: dict[str, Any]) -> dict[str, Any]:
    return {"properties": {**{name: {} for name in names}, **own}}


def _collect(answer: Any, schema: dict[str, Any], arguments: Optional[dict[str, Any]] = None, limits: CollectLimits = CollectLimits()) -> tuple[Collected, list[dict]]:
    asked: list[dict] = []

    async def call(args: dict[str, Any]) -> Any:
        asked.append(args)
        return answer(args)

    async def go() -> Collected:
        return await Collector(call, paging_of(schema), limits).all_of(arguments or {})

    return asyncio.run(go()), asked


def _slice(start: int, size: int = 5) -> list[dict]:
    return ROWS[start : start + size]


def _ids(collected: Collected) -> list[str]:
    return [row["id"] for row in collected.rows]


# --- every way of paging --------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "schema"),
    [
        (lambda a: {"items": _slice((a.get("page", 1) - 1) * 5), "page": a.get("page", 1), "total_pages": 5}, _schema("page")),
        (lambda a: {"items": _slice((a.get("page", 1) - 1) * 5), "total": 23}, _schema("page")),
        # Pages counted from 0, which only the answer says.
        (lambda a: {"items": _slice(a.get("page", 0) * 5), "page": a.get("page", 0), "totalPages": 5}, _schema("page")),
        # Pages counted from 0, which only the schema says, with no total.
        (lambda a: _slice(a.get("page", 0) * 5), _schema(page={"type": "integer", "minimum": 0})),
        # Nothing says how many there are: read until a page is empty.
        (lambda a: _slice((a.get("page", 1) - 1) * 5), _schema("page")),
        (lambda a: {"rows": _slice(a.get("offset", 0)), "count": 23}, _schema("offset")),
        # This count is of the page, not of the list.
        (lambda a: {"rows": (rows := _slice(a.get("offset", 0))), "count": len(rows)}, _schema("offset")),
        (lambda a: {"rows": _slice(a.get("startAt", 0)), "meta": {"totalCount": 23}}, _schema("startAt")),
        (lambda a: {"data": {"items": _slice(int(a.get("cursor", 0)))}, "next_cursor": str(int(a.get("cursor", 0)) + 5) if int(a.get("cursor", 0)) + 5 < 23 else None}, _schema("cursor")),
        (lambda a: {"items": _slice(int(a.get("pageToken", 0))), "nextPageToken": str(int(a.get("pageToken", 0)) + 5) if int(a.get("pageToken", 0)) + 5 < 23 else ""}, _schema("pageToken")),
    ],
)
def test_a_list_is_read_to_its_end_once(answer: Any, schema: dict[str, Any]):
    collected, _ = _collect(answer, schema)
    assert _ids(collected) == [row["id"] for row in ROWS]
    assert collected.cut is None


def _from(key: Optional[str]) -> int:
    return int(key.removeprefix("R-")) if key else 0


def _next(start: int) -> Optional[str]:
    return f"R-{start + 5}" if start + 5 < 23 else None


TEXT = {"type": "string"}


@pytest.mark.parametrize(
    ("answer", "schema"),
    [
        # The token two levels down, and nothing at all on the last page.
        (lambda a: {"results": _slice(s := _from(a.get("after"))), **({"paging": {"next": {"after": _next(s)}}} if _next(s) else {})}, _schema("after")),
        # The list and what says how it pages, three levels down.
        (lambda a: {"data": {"issues": {"nodes": _slice(s := _from(a.get("after"))), "pageInfo": {"hasNextPage": _next(s) is not None, "endCursor": _next(s)}}}}, _schema("after")),
        (lambda a: {"results": _slice(s := _from(a.get("start_cursor"))), "next_cursor": _next(s), "has_more": _next(s) is not None}, _schema("start_cursor")),
        # An id beside the list, which is not one record's.
        (lambda a: {"channel_id": "C1", "messages": _slice(s := _from(a.get("cursor"))), "response_metadata": {"next_cursor": _next(s) or ""}}, _schema("cursor")),
        # An offset that is a token.
        (lambda a: {"records": _slice(s := _from(a.get("offset"))), **({"offset": _next(s)} if _next(s) else {})}, _schema(offset=TEXT)),
        # The next page is asked for with the last record's id.
        (lambda a: {"data": _slice(s := _from(a["starting_after"]) + 1 if a.get("starting_after") else 0), "has_more": s + 5 < 23}, _schema("starting_after")),
    ],
    ids=["nested token", "graph query", "start cursor", "id in the envelope", "offset token", "last id"],
)
@pytest.mark.parametrize("size", [{}, {"limit": {"type": "integer", "default": 5}}], ids=["no size", "size"])
def test_the_ways_connected_apps_page(answer: Any, schema: dict[str, Any], size: dict[str, Any]):
    collected, _ = _collect(answer, {"properties": {**schema["properties"], **size}})
    assert _ids(collected) == [row["id"] for row in ROWS]
    # A last page with nothing on it to say so is only known to be the last by its size.
    assert collected.cut is None or not size


def test_a_record_with_a_total_of_its_own_is_still_one_record():
    page = page_of({"id": "inv_1", "total": 12, "lines": [{"sku": "A"}, {"sku": "B"}]})
    assert [row["id"] for row in page.rows] == ["inv_1"] and page.more is False


def test_an_answer_shorter_than_a_page_is_whole_though_it_does_not_say_so():
    schema = _schema("cursor", limit={"type": "integer", "maximum": 50})
    assert _collect(lambda a: {"items": ROWS}, schema)[0].cut is None


def test_an_mcp_answer_is_read_from_its_text_or_its_structured_content():
    as_text = {"content": [{"type": "text", "text": json.dumps({"items": ROWS})}]}
    structured = {"content": [{"type": "text", "text": "23 items"}], "structuredContent": {"items": ROWS}}
    assert len(page_of(as_text).rows) == len(page_of(structured).rows) == len(page_of({"result": ROWS}).rows) == 23
    with pytest.raises(NotRecords):
        page_of({"content": [{"type": "text", "text": "Twenty-three items."}]})


def test_one_record_with_lines_is_a_record_not_a_list_of_its_lines():
    page = page_of({"id": "inv_1", "lines": [{"sku": "A"}, {"sku": "B"}]})
    assert [row["id"] for row in page.rows] == ["inv_1"] and page.more is False


@pytest.mark.parametrize(
    ("answer", "schema", "why"),
    [
        (lambda a: {"items": _slice(0), "has_more": True}, _schema("status"), "takes no argument"),
        (lambda a: {"items": _slice(0), "total": 23}, _schema("status"), "takes no argument"),
        (lambda a: {"value": _slice(0), "@odata.nextLink": "https://api.test/items?$skiptoken=1"}, _schema("filter"), "takes no argument"),
        # As many as a page holds, and nothing says whether that is all.
        (lambda a: {"items": _slice(0, a["limit"])}, _schema(limit={"type": "integer", "maximum": 10}), "only the first page"),
        (lambda a: {"items": _slice(0)}, _schema("cursor"), "only the first page"),
        # The page asked for is ignored.
        (lambda a: {"items": _slice(0), "total": 23}, _schema("page"), "first page again"),
        (lambda a: _slice(0), _schema("page"), "same page twice"),
        (lambda a: {"items": _slice(0), "next_cursor": "same"}, _schema("cursor"), "same next page"),
        # Fewer came than the tool counts.
        (lambda a: {"items": _slice((a.get("page", 1) - 1) * 5, 5 if a.get("page", 1) < 3 else 2), "total": 23}, _schema("page"), "counts 23"),
    ],
)
def test_a_list_that_may_be_cut_short_is_never_called_whole(answer: Any, schema: dict[str, Any], why: str):
    collected, _ = _collect(answer, schema)
    assert collected.cut is not None and why in collected.cut


def test_limits_stop_a_collection_and_say_so():
    endless = lambda a: [{"id": f"{a.get('page', 1)}-{index}"} for index in range(5)]  # noqa: E731
    collected, asked = _collect(endless, _schema("page"), limits=CollectLimits(max_calls=4))
    assert len(asked) == 4 and len(collected.rows) == 20 and "stopped at a limit" in (collected.cut or "")
    collected, _ = _collect(endless, _schema("page"), limits=CollectLimits(max_rows=12))
    assert len(collected.rows) == 15 and "stopped at a limit" in (collected.cut or "")


def test_the_largest_page_the_schema_allows_is_asked_for_and_the_models_own_size_stands():
    answer = lambda a: {"items": _slice(a.get("offset", 0), a.get("limit", 5)), "total": 23}  # noqa: E731
    schema = _schema("offset", limit={"type": "integer", "maximum": 20})
    assert [args.get("limit") for args in _collect(answer, schema)[1]] == [20, 20]
    assert {args["limit"] for args in _collect(answer, schema, {"limit": 10})[1]} == {10}


@pytest.mark.parametrize(
    "failed", [{"isError": True, "content": [{"type": "text", "text": "no such status"}]}, {"error": "no such status"},
               {"content": [{"type": "text", "text": '{"error": "no such status"}'}]}]
)
def test_an_error_from_the_tool_is_an_error_not_a_record(failed: dict):
    with pytest.raises(ToolFailed, match="no such status"):
        _collect(lambda a: failed, _schema("page"))


# --- the database ---------------------------------------------------------------------


def _database(*rows: dict[str, Any]) -> Database:
    database = Database()
    database.put(Table("items", list(rows) or ROWS))
    return database


def _query(database: Database, sql: str, **limits: Any) -> tuple[list[str], list[list[Any]], bool]:
    return database.query(sql, **{"max_rows": 50, "seconds": 5, **limits})


def test_a_record_becomes_a_row_whatever_its_shape():
    database = _database(
        {"id": 1, "customer": {"id": 7, "name": "A"}, "lines": [{"q": 2}, {"q": 3}], "paid": True, "Note": None},
        {"id": 2, "customer": {"id": 8, "name": "B"}, "note": "x", "big": 10**30, "group": "g"},
    )
    assert _query(database, "SELECT customer_name, paid, note FROM items ORDER BY id")[1] == [["A", 1, None], ["B", None, "x"]]
    assert _query(database, "SELECT sum(j.value ->> 'q') FROM items, json_each(items.lines) j")[1] == [[5]]
    assert _query(database, 'SELECT big, "group" FROM items WHERE id = 2')[1] == [[str(10**30), "g"]]


def test_sums_come_back_without_floating_noise():
    assert _query(_database({"a": 0.1}, {"a": 0.2}), "SELECT sum(a) FROM items")[1] == [[0.3]]


def test_columns_say_what_a_query_needs_to_know():
    said = Table("t", [{"id": f"I-{index}", "status": "open" if index % 2 else "paid", "n": index, "tags": ["a"], "ok": True, "x": None if index else 1.5} for index in range(30)]).described()
    assert said["status"] == "one of 'open', 'paid'" and said["n"] == "integer" and said["ok"] == "true/false as 1/0"
    assert said["id"].startswith("text, such as 'I-0") and "json_each" in said["tags"] and said["x"] == "number; null in 29"


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM items", "DROP TABLE items", "INSERT INTO items VALUES (1,2,3)", "CREATE TABLE x (a)", "ATTACH '/tmp/stolen.db' AS other",
     "PRAGMA database_list", "VACUUM INTO '/tmp/stolen.db'", "SELECT load_extension('x')", "SELECT 1; DROP TABLE items", "", "nonsense",
     "UPDATE items SET id = 1 RETURNING id"],
)
def test_a_query_can_only_read(sql: str):
    database = _database()
    with pytest.raises(QueryRefused):
        _query(database, sql)
    assert _query(database, "SELECT count(*) FROM items")[1] == [[23]]


def test_a_query_that_would_not_end_or_would_fill_the_memory_is_stopped():
    database, started = _database(), time.monotonic()
    with pytest.raises(QueryRefused, match="stopped"):
        _query(database, "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n", seconds=0.3)
    assert time.monotonic() - started < 3
    with pytest.raises(QueryRefused):
        _query(database, "SELECT length(zeroblob(1000000000))")
    # The database still answers afterwards.
    assert _query(database, "SELECT count(*) FROM items")[1] == [[23]]


def test_table_names_need_no_quotes():
    assert [table_name(name) for name in ("Open Invoices", "2026", "order", "", "a;drop")] == ["open_invoices", "t_2026", "t_order", "records", "a_drop"]


# --- through ADK ----------------------------------------------------------------------


def list_invoices(status: str = "", page: int = 1) -> dict:
    """Lists invoices, a page at a time."""
    found = [{"id": f"inv_{index}", "customer_id": f"C-{index % 3}", "status": "open" if index % 2 else "paid", "amount": index * 1.1} for index in range(60)]
    found = [row for row in found if not status or row["status"] == status]
    return {"invoices": found[(page - 1) * 10 : page * 10], "page": page, "total": len(found)}


def get_customer(customer_id: str) -> dict:
    """Gets one customer."""
    return {"id": customer_id, "name": f"Customer {customer_id}"}


def delete_invoice(invoice_id: str) -> dict:
    """Deletes an invoice."""
    raise AssertionError("never called")


class Scripted(BaseLlm):
    model: str = "scripted"
    script: ClassVar[list[list[tuple[str, dict]]]] = []
    requests: ClassVar[list[list[types.Content]]] = []

    async def generate_content_async(self, llm_request: LlmRequest, stream: bool = False) -> AsyncGenerator[LlmResponse, None]:
        Scripted.requests.append([content.model_copy(deep=True) for content in llm_request.contents])
        step = len(Scripted.requests) - 1
        calls = Scripted.script[step] if step < len(Scripted.script) else []
        parts = [types.Part(function_call=types.FunctionCall(id=f"c{step}-{index}", name=name, args=args)) for index, (name, args) in enumerate(calls)]
        yield LlmResponse(content=types.Content(role="model", parts=parts or [types.Part(text="done")]))


def _app(settings: TableSettings = TableSettings()) -> App:
    sources = [FunctionTool(list_invoices), FunctionTool(get_customer), FunctionTool(delete_invoice)]
    tables = TableToolset(sources, may_collect=lambda tool, arguments: tool.name != "delete_invoice", settings=settings)
    return App(name="probe", root_agent=LlmAgent(name="probe", model=Scripted(), tools=[*sources, tables]))


def _run(*steps: list[tuple[str, dict]], runner: Optional[InMemoryRunner] = None, session: str = "s", settings: TableSettings = TableSettings()) -> list[dict]:
    """What each call of the script came back with."""
    Scripted.script, Scripted.requests = list(steps), []
    runner = runner or InMemoryRunner(app=_app(settings))

    async def go() -> list[dict]:
        if await runner.session_service.get_session(app_name="probe", user_id="u", session_id=session) is None:
            await runner.session_service.create_session(app_name="probe", user_id="u", session_id=session)
        out: list[dict] = []
        async for event in runner.run_async(user_id="u", session_id=session, new_message=types.Content(role="user", parts=[types.Part(text="go")])):
            out += [response.response for response in event.get_function_responses()]
        return out

    return asyncio.run(go())


COLLECT = ("collect_records", {"tool": "list_invoices", "table": "invoices"})
TOTAL = ("query_records", {"sql": "SELECT count(*), sum(amount) FROM invoices WHERE status = 'open'"})


def test_a_whole_list_is_answered_without_its_records_in_the_prompt():
    collected, total = _run([COLLECT], [TOTAL])
    assert collected["records"] == 60 and collected["whole_list"] is True
    assert total["rows"] == [[30, 990]]
    assert "inv_41" not in str(Scripted.requests[-1])


def test_one_call_per_row_of_another_table():
    answers = _run([COLLECT], [("collect_records", {"tool": "get_customer", "table": "customers", "for_each": "SELECT DISTINCT customer_id FROM invoices"})],
                   [("query_records", {"sql": "SELECT name, arg_customer_id FROM customers ORDER BY 1"})])
    assert answers[-1]["rows"] == [[f"Customer C-{index}", f"C-{index}"] for index in range(3)]


def test_a_tool_the_product_does_not_allow_is_never_called():
    refused, = _run([("collect_records", {"tool": "delete_invoice", "table": "x", "arguments": {"invoice_id": "inv_1"}})])
    assert "can't be collected from" in refused["error"]


def test_a_tool_no_toolset_lists_is_found_by_its_name_and_asked_about_like_any_other():
    looked: list[str] = []

    async def find(name: str, context: ToolContext) -> Optional[BaseTool]:
        looked.append(f"{context.user_id}:{name}")
        return {"BILLS_LIST": FunctionTool(list_invoices), "BILLS_DELETE": FunctionTool(delete_invoice)}.get(name)

    tables = TableToolset([FunctionTool(get_customer)], may_collect=lambda tool, arguments: tool.name != "delete_invoice", find_tool=find)
    runner = InMemoryRunner(app=App(name="probe", root_agent=LlmAgent(name="probe", model=Scripted(), tools=[tables])))
    names = ("BILLS_LIST", "BILLS_DELETE", "BILLS_NONE", "get_customer")
    listed, deleted, missing, _ = _run([("collect_records", {"tool": name, "table": "bills"}) for name in names], runner=runner)
    assert listed["records"] == 60 and listed["whole_list"] is True
    assert "can't be collected from" in deleted["error"] and "no tool 'BILLS_NONE'" in missing["error"]
    # Never for a tool the sources have.
    assert sorted(looked) == ["u:BILLS_DELETE", "u:BILLS_LIST", "u:BILLS_NONE"]


def test_an_erased_conversations_tables_are_forgotten():
    app = _app()
    runner = InMemoryRunner(app=app)
    tables = next(tool for tool in app.root_agent.tools if isinstance(tool, TableToolset))
    task = f"one{TASK_SESSION_MARK}1"
    for session in ("one", task, "two", "three"):
        _run([COLLECT], runner=runner, session=session)

    def has(session: str) -> bool:
        return "rows" in _run([TOTAL], runner=runner, session=session)[0]

    tables.forget("probe", "u", "one")
    tables.forget("probe", "somebody else")
    assert [has(session) for session in ("one", task, "two", "three")] == [False, False, True, True]
    tables.forget("probe", "u")
    assert [has(session) for session in ("two", "three")] == [False, False]


def test_a_call_that_cannot_work_says_what_would():
    unknown, wrong = _run([("collect_records", {"tool": "list_bills", "table": "x"}), ("collect_records", {"tool": "list_invoices", "table": "x", "arguments": {"state": "open"}})])
    assert "no tool 'list_bills'" in unknown["error"]
    assert "'state'" in wrong["error"] and "status" in wrong["parameters"]["properties"]
    early, = _run([TOTAL])
    assert "collect_records first" in early["error"]
    _, bad = _run([COLLECT], [("query_records", {"sql": "SELECT nope FROM invoices"})])
    assert "nope" in bad["error"] and "amount" in bad["tables"]["invoices"]


def test_a_long_answer_is_cut_and_says_so():
    _, many = _run([COLLECT], [("query_records", {"sql": "SELECT * FROM invoices"})], settings=TableSettings(max_answer_rows=7))
    assert len(many["rows"]) == 7 and "first 7 rows" in many["note"]


def test_another_conversation_never_sees_a_table():
    runner = InMemoryRunner(app=_app())
    _run([COLLECT], runner=runner, session="mine")
    other, = _run([TOTAL], runner=runner, session="theirs")
    assert "No tables yet" in other["error"]


def test_tables_outlive_the_process_where_the_conversation_keeps_files():
    before = conversation_files._rule
    set_rule(FilesRule(enabled=lambda: True, in_conversation=lambda state: True))
    try:
        first = InMemoryRunner(app=_app())
        _run([COLLECT], runner=first)
        # Another process: a new app with an empty memory, on the same sessions and files.
        second = InMemoryRunner(app=_app())
        second.session_service, second.artifact_service = first.session_service, first.artifact_service
        total, = _run([TOTAL], runner=second)
        assert total["rows"] == [[30, 990]]
    finally:
        set_rule(before)


def test_two_lists_collected_in_one_step_are_both_there():
    _, _, joined = _run([COLLECT, ("collect_records", {"tool": "list_invoices", "table": "paid", "arguments": {"status": "paid"}})],
                        [("query_records", {"sql": "SELECT count(*) FROM invoices JOIN paid USING (id)"})])
    assert joined["rows"] == [[30]]
