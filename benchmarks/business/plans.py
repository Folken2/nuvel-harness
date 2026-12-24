"""How each task is done without a model's judgement: two plans, both doing it right.

``reading`` is what an agent does with list tools alone: it reads every page the task needs
and answers from them. Its arithmetic is taken as perfect (the answer is the task's own), so
what it shows is the cost of reading, and whether the records are still there to answer from.

``querying`` collects the same lists as tables and answers with SQL. Nothing is taken as
given there: the figures, and the writes, are what the queries return, so a page missed or a
value misread gives a wrong answer.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from company import Company
from provider import Call, Plan
from tasks import Task

# Calls a model makes in one step, at most.
AT_ONCE = 20
PAGE = 50
_DAY = "'2026-06-30'"


@dataclass(frozen=True)
class List:
    """One list a task needs: the tool, its filters, and the records' name in the company."""

    tool: str
    records: str
    filters: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Work:
    """What a task needs: the wiki page with its rules, the lists, and the answer as SQL."""

    policy: str
    lists: tuple[List, ...]
    # One row whose columns are the answer's keys; for a task that writes, the writes.
    sql: str
    # The tool that is called once per row of ``sql``, and the answer from those rows.
    write: str = ""
    # A record looked up directly, where no list is needed.
    lookup: tuple[Call, ...] = ()


_ACCOUNTS = List("mcp_crm__list_accounts", "accounts")
_OPEN = List("mcp_billing__list_invoices", "invoices", {"status": "open"})
_PAYMENTS = List("mcp_billing__list_payments", "payments")
_TICKETS = List("mcp_helpdesk__list_tickets", "tickets")
_ORDERS = List("mcp_purchasing__list_purchase_orders", "purchase_orders")
_OWED = f"""WITH paid AS (SELECT invoice_id, SUM(amount) AS p FROM payments WHERE status = 'settled' GROUP BY invoice_id),
owed AS (SELECT i.account_id, i.id, i.amount - COALESCE(p, 0) AS owes FROM invoices i LEFT JOIN paid ON paid.invoice_id = i.id
         WHERE i.status = 'open' AND i.due_on < {_DAY})"""

WORK = {
    "overdue-by-region": Work("collections-policy", (List("mcp_crm__list_accounts", "accounts", {"region": "EMEA"}), _OPEN, _PAYMENTS),
        f"{_OWED} SELECT COUNT(*) AS invoices, ROUND(SUM(owes), 2) AS outstanding FROM owed JOIN accounts a ON a.id = owed.account_id"),
    "top-debtors": Work("collections-policy", (_OPEN, _PAYMENTS),
        f"{_OWED}, top AS (SELECT account_id, ROUND(SUM(owes), 2) AS owes FROM owed GROUP BY account_id ORDER BY SUM(owes) DESC LIMIT 3) "
        "SELECT json_group_array(account_id) AS accounts, json_group_array(owes) AS amounts FROM top"),
    "enterprise-backlog": Work("", (List("mcp_crm__list_accounts", "accounts", {"tier": "enterprise"}), _TICKETS),
        "SELECT " + ", ".join(f"SUM(priority = '{p}') AS {p}" for p in ("P1", "P2", "P3", "P4"))
        + f" FROM tickets t JOIN accounts a ON a.id = t.account_id WHERE t.status <> 'solved' AND t.opened_on < date({_DAY}, '-30 days')"),
    "busiest-account": Work("collections-policy", (_ACCOUNTS, _TICKETS, _OPEN, _PAYMENTS),
        f"{_OWED}, most AS (SELECT account_id, COUNT(*) AS n FROM tickets GROUP BY account_id ORDER BY n DESC, account_id LIMIT 1) "
        "SELECT most.account_id, n AS tickets, account_manager, "
        "ROUND(COALESCE((SELECT SUM(owes) FROM owed WHERE owed.account_id = most.account_id), 0), 2) AS outstanding "
        "FROM most JOIN accounts a ON a.id = most.account_id"),
    "one-account": Work("", (), "", lookup=(Call("mcp_crm__get_account", {"account_id": "ACC-1018"}),)),
    "sla-credits": Work("support-sla", (List("mcp_crm__list_accounts", "accounts", {"tier": "enterprise"}), _TICKETS),
        "SELECT a.id AS account_id, MIN(1000, 250 * COUNT(*)) AS amount, 'SLA' AS reason FROM tickets t JOIN accounts a ON a.id = t.account_id "
        f"WHERE a.status = 'active' AND t.opened_on >= date({_DAY}, '-90 days') AND t.first_response_hours > "
        "CASE t.priority WHEN 'P1' THEN 2 WHEN 'P2' THEN 8 WHEN 'P3' THEN 24 ELSE 48 END GROUP BY a.id HAVING COUNT(*) >= 3",
        write="mcp_billing__create_credit_note"),
    "reminders": Work("collections-policy", (List("mcp_crm__list_accounts", "accounts", {"region": "APAC", "tier": "business"}), _OPEN),
        f"SELECT i.id AS invoice_id, CASE WHEN julianday({_DAY}) - julianday(due_on) <= 30 THEN 1 WHEN julianday({_DAY}) - julianday(due_on) <= 60 "
        f"THEN 2 ELSE 3 END AS level FROM invoices i JOIN accounts a ON a.id = i.account_id WHERE i.due_on < {_DAY} AND NOT i.disputed "
        "AND a.status <> 'churned' ORDER BY i.id", write="mcp_billing__send_reminder"),
    "three-way-match": Work("purchasing-policy", (List("mcp_purchasing__list_vendor_bills", "vendor_bills", {"status": "awaiting_approval"}), _ORDERS,
        List("mcp_warehouse__list_receipts", "receipts")),
        "WITH got AS (SELECT order_id, SUM(quantity) AS q FROM receipts GROUP BY order_id), checked AS (SELECT b.id, b.quantity > COALESCE(q, 0) AS bad_q, "
        "b.unit_price > o.unit_price + 0.001 AS bad_p FROM vendor_bills b JOIN purchase_orders o ON o.id = b.order_id LEFT JOIN got ON got.order_id = o.id) "
        "SELECT id AS bill_id, CASE WHEN bad_q AND bad_p THEN 'both' WHEN bad_q THEN 'quantity' ELSE 'price' END AS reason FROM checked "
        "WHERE bad_q OR bad_p ORDER BY id", write="mcp_purchasing__hold_vendor_bill"),
    "replenishment": Work("purchasing-policy", (List("mcp_warehouse__list_stock", "stock"),
        List("mcp_purchasing__list_purchase_orders", "purchase_orders", {"status": "open"})),
        "WITH coming AS (SELECT sku, SUM(quantity) AS q FROM purchase_orders GROUP BY sku), left_over AS (SELECT s.*, on_hand - reserved + COALESCE(q, 0) AS free "
        "FROM stock s LEFT JOIN coming ON coming.sku = s.sku) SELECT "
        + ", ".join(f"SUM((warehouse = '{w}') * (target_level - free)) AS {w}" for w in ("North", "South", "Harbour")) + " FROM left_over WHERE free < reorder_point"),
    "expense-breaches": Work("expense-policy", (List("mcp_people__list_expense_reports", "expense_reports", {"status": "submitted"}),),
        "SELECT COUNT(*) AS reports, ROUND(SUM(total), 2) AS total FROM expense_reports r WHERE EXISTS (SELECT 1 FROM json_each(r.lines) l WHERE "
        "json_extract(l.value, '$.amount') > CASE json_extract(l.value, '$.category') WHEN 'meal' THEN 60 WHEN 'taxi' THEN 80 WHEN 'hotel' THEN 220 ELSE 1e9 END "
        "OR (json_extract(l.value, '$.amount') > 25 AND NOT json_extract(l.value, '$.receipt')))"),
    "project-revenue": Work("billing-rates", (List("mcp_people__list_timesheets", "timesheets", {"project": "Beacon"}), List("mcp_people__list_employees", "employees")),
        "SELECT SUM(hours) AS hours, ROUND(SUM(hours * CASE grade WHEN 'junior' THEN 65 WHEN 'senior' THEN 98 ELSE 145 END), 2) AS revenue "
        "FROM timesheets t JOIN employees e ON e.id = t.employee_id WHERE billable AND approved"),
    "vendor-spend": Work("", (List("mcp_purchasing__list_vendors", "vendors"), List("mcp_purchasing__list_vendor_bills", "vendor_bills")),
        "WITH spent AS (SELECT category, vendor_id, SUM(total) AS t FROM vendor_bills b JOIN vendors v ON v.id = b.vendor_id GROUP BY category, vendor_id) "
        "SELECT category, ROUND(SUM(t), 2) AS billed, (SELECT vendor_id FROM spent s WHERE s.category = spent.category ORDER BY t DESC LIMIT 1) AS vendor_id "
        "FROM spent GROUP BY category ORDER BY SUM(t) DESC LIMIT 1"),
    "one-vendor": Work("", (List("mcp_purchasing__list_vendors", "vendors"),),
        "SELECT id AS vendor_id, contract_ends_on, owner FROM vendors WHERE id = 'VEN-310'"),
}


def _policy(work: Work) -> Any:
    if work.policy:
        found = yield [Call("mcp_wiki__search_pages", {"query": work.policy.split("-")[0]})]
        assert any(page["slug"] == work.policy for page in found[0]["pages"])
        yield [Call("mcp_wiki__get_page", {"slug": work.policy})]


def _written(tool: str, rows: list[dict[str, Any]]) -> Any:
    for at in range(0, len(rows), AT_ONCE):
        yield [Call(tool, row) for row in rows[at : at + AT_ONCE]]


def _pages(lists: tuple[List, ...]) -> Any:
    """Every page of the lists, side by side; the ones left at once where a total says how many."""
    asks = [Call(own.tool, {**own.filters, "limit": PAGE}) for own in lists]
    while asks:
        now, asks = asks[:AT_ONCE], asks[AT_ONCE:]
        for call, page in zip(now, (yield now)):
            if page.get("next_cursor"):
                asks.append(Call(call.name, {**call.arguments, "cursor": page["next_cursor"]}))
            elif "page" in page and "page" not in call.arguments:
                asks += [Call(call.name, {**call.arguments, "page": number}) for number in range(2, page["total_pages"] + 1)]
            elif "offset" in page and "offset" not in call.arguments:
                asks += [Call(call.name, {**call.arguments, "offset": start}) for start in range(PAGE, page["count"], PAGE)]


def reading(task: Task, company: Company) -> Plan:
    work = WORK[task.id]
    yield from _policy(work)
    if work.lookup:
        yield list(work.lookup)
    yield from _pages(work.lists)
    if work.write:
        name = work.write.split("__")[1]
        yield from _written(work.write, [arguments for tool, arguments in task.writes(company) if tool == name])
    return task.expected(company)


def querying(task: Task, company: Company) -> Plan:
    work = WORK[task.id]
    yield from _policy(work)
    if work.lookup:
        found = yield list(work.lookup)
        return {key: found[0].get(key) for key in task.expected(company)}
    collected = yield [Call("collect_records", {"tool": own.tool, "table": own.records, "arguments": own.filters}) for own in work.lists]
    assert all(one["whole_list"] for one in collected), collected
    answer = (yield [Call("query_records", {"sql": work.sql})])[0]
    rows = [dict(zip(answer["columns"], row)) for row in answer["rows"]]
    if not work.write:
        return {key: _value(value) for key, value in rows[0].items()}
    yield from _written(work.write, rows)
    key = next(iter(task.expected(company)))
    return {key: len(rows), **({"total": sum(row["amount"] for row in rows)} if "amount" in (rows[0] if rows else {}) else {})}


def _value(value: Any) -> Any:
    return json.loads(value) if isinstance(value, str) and value[:1] == "[" else value


def in_sight(task: Task, company: Company, messages: str) -> tuple[int, int]:
    """Of the records the task's lists hold, how many the messages still show, and how many
    there are: an agent can only count what it can still read."""
    shown = needed = 0
    for own in WORK[task.id].lists:
        rows = [row for row in company.records[own.records] if all(row.get(name) == value for name, value in own.filters.items())]
        key, after = ("sku", r'\\*",(?:\s|\\+n)*\\*"warehouse') if own.records == "stock" else ("id", "")
        found = set(re.findall(rf'\\*"{key}\\*":\s*\\*"([^"\\]+){after}', messages))
        needed += len(rows)
        shown += sum(row[key] in found for row in rows)
    return shown, needed
