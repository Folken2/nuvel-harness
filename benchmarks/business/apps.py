"""The company's apps as an agent reaches them: seven servers' tools, named as an MCP
mount names them (``mcp_<server>__<tool>``).

Lists come a page at a time and in the three ways real APIs page: by page number, by
cursor and by offset. No list adds anything up. Beside the tools the tasks need, every
server has the ones nobody asks for here, which is what an agent's tool list looks like.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from typing import Any, Optional

from google.adk.tools.base_tool import BaseTool
from google.genai import types

from company import Company

PAGE = 25
MOST = 50
# What a server's answer takes to come back.
LATENCY_SECONDS = 0.15

Answer = Callable[[dict[str, Any]], dict[str, Any]]


class AppTool(BaseTool):
    """One tool of a server, answering from the made-up company."""

    def __init__(self, name: str, description: str, schema: dict[str, Any], answer: Answer, read_only: bool) -> None:
        super().__init__(name=name, description=description)
        self._schema = schema
        self._answer = answer
        self.read_only = read_only

    def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
        return types.FunctionDeclaration(name=self.name, description=self.description, parameters_json_schema=self._schema)

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        await asyncio.sleep(LATENCY_SECONDS)
        unknown = sorted(set(args) - set(self._schema["properties"]))
        missing = [name for name in self._schema["required"] if args.get(name) in (None, "")]
        if unknown or missing:
            text = json.dumps({"error": "invalid_arguments", "unknown": unknown, "missing": missing})
            return {"content": [{"type": "text", "text": text}], "isError": True}
        # As an MCP server answers: one text item, indented JSON.
        return {"content": [{"type": "text", "text": json.dumps(self._answer(args), indent=2)}]}


def _schema(properties: dict[str, Any], required: tuple[str, ...] = ()) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)}


def _text(description: str, *choices: str) -> dict[str, Any]:
    return {"type": "string", "description": description, **({"enum": list(choices)} if choices else {})}


def _whole(description: str) -> dict[str, Any]:
    return {"type": "integer", "description": description}


def _size(args: dict[str, Any]) -> int:
    return max(1, min(MOST, int(args.get("limit") or PAGE)))


def _matching(rows: list[dict[str, Any]], args: dict[str, Any], filters: tuple[str, ...]) -> list[dict[str, Any]]:
    return [row for row in rows if all(args.get(name) in (None, "") or row.get(name) == args[name] for name in filters)]


def _by_page(key: str, rows: list[dict[str, Any]], filters: tuple[str, ...]) -> Answer:
    def answer(args: dict[str, Any]) -> dict[str, Any]:
        found, size, page = _matching(rows, args, filters), _size(args), max(1, int(args.get("page") or 1))
        return {key: found[(page - 1) * size : page * size], "page": page, "total_pages": -(-len(found) // size), "total": len(found)}

    return answer


def _by_cursor(key: str, rows: list[dict[str, Any]], filters: tuple[str, ...]) -> Answer:
    def answer(args: dict[str, Any]) -> dict[str, Any]:
        found, size = _matching(rows, args, filters), _size(args)
        start = int(str(args["cursor"]).removeprefix("c_")) if args.get("cursor") else 0
        more = start + size < len(found)
        return {"data": {key: found[start : start + size]}, "has_more": more, "next_cursor": f"c_{start + size}" if more else None}

    return answer


def _by_offset(key: str, rows: list[dict[str, Any]], filters: tuple[str, ...]) -> Answer:
    def answer(args: dict[str, Any]) -> dict[str, Any]:
        found, size, start = _matching(rows, args, filters), _size(args), max(0, int(args.get("offset") or 0))
        return {key: found[start : start + size], "offset": start, "count": len(found)}

    return answer


_PAGING = {
    _by_page: {"page": _whole("Page number, from 1.")},
    _by_cursor: {"cursor": _text("Where to go on, from next_cursor of the page before.")},
    _by_offset: {"offset": _whole("How many records to skip.")},
}

# Tools a server has that no task needs: (name, what it says).
_UNUSED = {
    "crm": ("create_contact", "merge_accounts", "list_campaigns", "update_opportunity", "list_opportunities", "export_segment", "log_call"),
    "billing": ("void_invoice", "create_invoice", "list_tax_rates", "update_payment_method", "refund_payment", "list_subscriptions"),
    "helpdesk": ("create_ticket", "merge_tickets", "list_macros", "add_comment", "list_satisfaction_ratings", "set_out_of_office"),
    "purchasing": ("approve_order", "cancel_order", "list_contracts", "invite_vendor", "list_approval_chains"),
    "warehouse": ("move_stock", "start_count", "list_docks", "print_labels", "list_carriers"),
    "people": ("request_leave", "list_holidays", "update_profile", "list_open_roles", "book_review"),
    "wiki": ("create_page", "list_spaces", "watch_page", "list_page_versions"),
}


def app_tools(company: Company) -> list[BaseTool]:
    tools: list[BaseTool] = []

    def add(server: str, name: str, says: str, properties: dict[str, Any], answer: Answer, *, required: tuple[str, ...] = (), read_only: bool = True) -> None:
        tools.append(AppTool(f"mcp_{server}__{name}", says, _schema(properties, required), answer, read_only))

    def listing(server: str, name: str, records: str, paging: Any, filters: dict[str, Any]) -> None:
        properties = {**filters, "limit": _whole(f"Records a page, {PAGE} unless set, {MOST} at most."), **_PAGING[paging]}
        says = f"Lists {records.replace('_', ' ')}, a page at a time." + (" Can be filtered." if filters else "")
        add(server, name, says, properties, paging(records, company.records[records], tuple(filters)))

    def getting(server: str, name: str, records: str, argument: str) -> None:
        rows = company.by_id(records)
        add(server, name, f"Gets one record of {records.replace('_', ' ')} by its id.", {argument: _text("The record's id.")},
            lambda args: rows.get(args[argument]) or {"error": "not_found"}, required=(argument,))

    def writing(server: str, name: str, says: str, properties: dict[str, Any]) -> None:
        def answer(args: dict[str, Any]) -> dict[str, Any]:
            company.writes.append((name, dict(args)))
            return {"ok": True, "reference": f"W-{len(company.writes):04d}"}

        add(server, name, says, properties, answer, required=tuple(properties), read_only=False)

    listing("crm", "list_accounts", "accounts", _by_page, {
        "region": _text("Only this region.", "EMEA", "AMER", "APAC"), "tier": _text("Only this tier.", "enterprise", "business", "starter")})
    getting("crm", "get_account", "accounts", "account_id")
    add("crm", "search_accounts", "Finds accounts whose name has these words.", {"query": _text("Words of the name.")},
        lambda args: {"accounts": [row for row in company.records["accounts"] if args["query"].lower() in row["name"].lower()]}, required=("query",))
    listing("billing", "list_invoices", "invoices", _by_cursor, {
        "status": _text("Only this status.", "open", "paid", "void"), "account_id": _text("Only this account's.")})
    getting("billing", "get_invoice", "invoices", "invoice_id")
    listing("billing", "list_payments", "payments", _by_cursor, {"invoice_id": _text("Only this invoice's."), "account_id": _text("Only this account's.")})
    writing("billing", "create_credit_note", "Issues a credit note to an account.", {
        "account_id": _text("The account."), "amount": {"type": "number", "description": "In EUR."}, "reason": _text("Why.")})
    writing("billing", "send_reminder", "Sends a payment reminder for one invoice.", {
        "invoice_id": _text("The invoice."), "level": _whole("1, 2 or 3.")})
    listing("helpdesk", "list_tickets", "tickets", _by_offset, {
        "status": _text("Only this status.", "open", "pending", "solved"), "priority": _text("Only this priority.", "P1", "P2", "P3", "P4"),
        "account_id": _text("Only this account's.")})
    getting("helpdesk", "get_ticket", "tickets", "ticket_id")

    listing("purchasing", "list_vendors", "vendors", _by_page, {"category": _text("Only this category.")})
    listing("purchasing", "list_purchase_orders", "purchase_orders", _by_page, {
        "status": _text("Only this status.", "open", "received", "cancelled"), "vendor_id": _text("Only this vendor's.")})
    listing("purchasing", "list_vendor_bills", "vendor_bills", _by_offset, {
        "status": _text("Only this status.", "awaiting_approval", "paid"), "vendor_id": _text("Only this vendor's.")})
    writing("purchasing", "hold_vendor_bill", "Puts a vendor's bill on hold.", {
        "bill_id": _text("The bill."), "reason": _text("Why.", "quantity", "price", "both")})
    listing("warehouse", "list_receipts", "receipts", _by_cursor, {"order_id": _text("Only this order's.")})
    listing("warehouse", "list_stock", "stock", _by_page, {"warehouse": _text("Only this warehouse.", "North", "South", "Harbour")})
    listing("people", "list_employees", "employees", _by_page, {"department": _text("Only this department.")})
    listing("people", "list_expense_reports", "expense_reports", _by_offset, {
        "status": _text("Only this status.", "submitted", "approved"), "employee_id": _text("Only this person's.")})
    listing("people", "list_timesheets", "timesheets", _by_cursor, {
        "project": _text("Only this project."), "employee_id": _text("Only this person's.")})

    add("wiki", "search_pages", "Finds pages of the company wiki by words.", {"query": _text("Words to look for.")},
        lambda args: {"pages": [
            {"slug": slug, "title": page["title"]} for slug, page in company.wiki.items()
            if any(word in f"{slug} {page['title']} {page['body']}".lower() for word in args["query"].lower().split())]}, required=("query",))
    add("wiki", "get_page", "Reads a page of the company wiki.", {"slug": _text("The page's slug, from search_pages.")},
        lambda args: company.wiki.get(args["slug"]) or {"error": "not_found"}, required=("slug",))

    for server, names in _UNUSED.items():
        for name in names:
            add(server, name, f"{name.replace('_', ' ').capitalize()} in {server}. Needs the matching permission in the workspace.", {
                "id": _text("The record it is about."), "note": _text("Free text kept with the change."),
                "options": {"type": "object", "description": "Further fields, by name, as the server's own documentation lists them."}},
                lambda args: {"error": "not_enabled_for_this_workspace"}, read_only=name.startswith("list_"))
    return tools
