"""What the agent is asked, and what is right, worked out from the records themselves.

Two sets. ``dev`` is what a change to the harness is tuned on. ``held_out`` asks about
other apps with other questions: it is run to check a change, never to shape one.

A task is passed when the ``RESULT:`` line holds every expected value and the tools wrote
exactly what they should have: nothing missing, nothing extra. No model judges.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Optional

from company import TODAY, Company

Writes = list[tuple[str, dict[str, Any]]]


@dataclass(frozen=True)
class Task:
    id: str
    held_out: bool
    ask: str
    expected: Callable[[Company], dict[str, Any]]
    writes: Callable[[Company], Writes] = lambda company: []


def _cents(value: Any) -> int:
    return round(float(value) * 100)


# --- sales ----------------------------------------------------------------------------


def _outstanding(company: Company) -> dict[str, int]:
    """Cents still owed on each overdue invoice, by its id."""
    paid: dict[str, int] = defaultdict(int)
    for payment in company.records["payments"]:
        if payment["status"] == "settled":
            paid[payment["invoice_id"]] += _cents(payment["amount"])
    return {
        row["id"]: _cents(row["amount"]) - paid[row["id"]]
        for row in company.records["invoices"]
        if row["status"] == "open" and date.fromisoformat(row["due_on"]) < TODAY
    }


def _overdue_by_region(company: Company) -> dict[str, Any]:
    accounts, invoices = company.by_id("accounts"), company.by_id("invoices")
    mine = {i: owed for i, owed in _outstanding(company).items() if accounts[invoices[i]["account_id"]]["region"] == "EMEA"}
    return {"invoices": len(mine), "outstanding": sum(mine.values()) / 100}


def _top_debtors(company: Company) -> dict[str, Any]:
    owed: dict[str, int] = defaultdict(int)
    for invoice, cents in _outstanding(company).items():
        owed[company.by_id("invoices")[invoice]["account_id"]] += cents
    top = sorted(owed.items(), key=lambda item: -item[1])[:3]
    return {"accounts": [account for account, _ in top], "amounts": [cents / 100 for _, cents in top]}


def _enterprise_backlog(company: Company) -> dict[str, Any]:
    accounts = company.by_id("accounts")
    counts = {priority: 0 for priority in ("P1", "P2", "P3", "P4")}
    for ticket in company.records["tickets"]:
        old = date.fromisoformat(ticket["opened_on"]) < TODAY - timedelta(days=30)
        if ticket["status"] != "solved" and old and accounts[ticket["account_id"]]["tier"] == "enterprise":
            counts[ticket["priority"]] += 1
    return counts


def _busiest_account(company: Company) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for ticket in company.records["tickets"]:
        counts[ticket["account_id"]] += 1
    most = max(counts.values())
    account = min(name for name, count in counts.items() if count == most)
    owed = sum(cents for i, cents in _outstanding(company).items() if company.by_id("invoices")[i]["account_id"] == account)
    return {"account_id": account, "tickets": most, "account_manager": company.by_id("accounts")[account]["account_manager"], "outstanding": owed / 100}


def _one_account(company: Company) -> dict[str, Any]:
    account = company.records["accounts"][17]
    return {"billing_email": account["billing_email"], "tier": account["tier"]}


_TARGETS = {"enterprise": {"P1": 2, "P2": 8, "P3": 24, "P4": 48}, "business": {"P1": 4, "P2": 12, "P3": 48, "P4": 72}}


def _credits(company: Company) -> dict[str, int]:
    accounts, breaches = company.by_id("accounts"), defaultdict(int)
    for ticket in company.records["tickets"]:
        account = accounts[ticket["account_id"]]
        recent = date.fromisoformat(ticket["opened_on"]) >= TODAY - timedelta(days=90)
        if account["tier"] == "enterprise" and account["status"] == "active" and recent:
            breaches[account["id"]] += ticket["first_response_hours"] > _TARGETS["enterprise"][ticket["priority"]]
    return {account: min(1000, 250 * count) for account, count in breaches.items() if count >= 3}


def _reminders(company: Company) -> Writes:
    accounts, out = company.by_id("accounts"), []
    for row in company.records["invoices"]:
        late = (TODAY - date.fromisoformat(row["due_on"])).days
        account = accounts[row["account_id"]]
        if row["status"] != "open" or late < 1 or row["disputed"] or account["status"] == "churned":
            continue
        if account["region"] == "APAC" and account["tier"] == "business":
            out.append(("send_reminder", {"invoice_id": row["id"], "level": 1 if late <= 30 else 2 if late <= 60 else 3}))
    return out


# --- operations -----------------------------------------------------------------------


def _failed_bills(company: Company) -> dict[str, str]:
    orders, received = company.by_id("purchase_orders"), defaultdict(int)
    for receipt in company.records["receipts"]:
        received[receipt["order_id"]] += receipt["quantity"]
    out = {}
    for bill in company.records["vendor_bills"]:
        order = orders[bill["order_id"]]
        quantity = bill["quantity"] > received[order["id"]]
        price = _cents(bill["unit_price"]) > _cents(order["unit_price"])
        if bill["status"] == "awaiting_approval" and (quantity or price):
            out[bill["id"]] = "both" if quantity and price else "quantity" if quantity else "price"
    return out


def _replenishment(company: Company) -> dict[str, Any]:
    coming: dict[str, int] = defaultdict(int)
    for order in company.records["purchase_orders"]:
        if order["status"] == "open":
            coming[order["sku"]] += order["quantity"]
    totals = {"North": 0, "South": 0, "Harbour": 0}
    for item in company.records["stock"]:
        available = item["on_hand"] - item["reserved"] + coming[item["sku"]]
        if available < item["reorder_point"]:
            totals[item["warehouse"]] += item["target_level"] - available
    return totals


def _expense_breaches(company: Company) -> dict[str, Any]:
    limits, bad = {"meal": 60, "taxi": 80, "hotel": 220}, []
    for report in company.records["expense_reports"]:
        if report["status"] == "submitted" and any(
            line["amount"] > limits.get(line["category"], float("inf")) or (line["amount"] > 25 and not line["receipt"]) for line in report["lines"]
        ):
            bad.append(report)
    return {"reports": len(bad), "total": sum(_cents(report["total"]) for report in bad) / 100}


def _project_revenue(company: Company) -> dict[str, Any]:
    grade = {row["id"]: row["grade"] for row in company.records["employees"]}
    rates, hours, cents = {"junior": 65, "senior": 98, "principal": 145}, 0.0, 0
    for row in company.records["timesheets"]:
        if row["project"] == "Beacon" and row["billable"] and row["approved"]:
            hours += row["hours"]
            cents += _cents(row["hours"] * rates[grade[row["employee_id"]]])
    return {"hours": hours, "revenue": cents / 100}


def _vendor_spend(company: Company) -> dict[str, Any]:
    vendors, by_category, by_vendor = company.by_id("vendors"), defaultdict(int), defaultdict(int)
    for bill in company.records["vendor_bills"]:
        category = vendors[bill["vendor_id"]]["category"]
        by_category[category] += _cents(bill["total"])
        by_vendor[category, bill["vendor_id"]] += _cents(bill["total"])
    category = max(by_category, key=lambda name: by_category[name])
    vendor = max((key for key in by_vendor if key[0] == category), key=lambda key: by_vendor[key])
    return {"category": category, "billed": by_category[category] / 100, "vendor_id": vendor[1]}


def _one_vendor(company: Company) -> dict[str, Any]:
    vendor = company.records["vendors"][9]
    return {"vendor_id": vendor["id"], "contract_ends_on": vendor["contract_ends_on"], "owner": vendor["owner"]}


TASKS = (
    Task("overdue-by-region", False, "How many invoices of our EMEA accounts are overdue today, and how much is still outstanding on them in total? "
         "Use the definitions in our collections policy.\nRESULT keys: invoices (a number), outstanding (EUR).", _overdue_by_region),
    Task("top-debtors", False, "Which three accounts owe us the most on overdue invoices, by the collections policy's definition of outstanding? "
         "Largest first.\nRESULT keys: accounts (three account ids in order), amounts (the three EUR amounts in the same order).", _top_debtors),
    Task("enterprise-backlog", False, "Count the tickets that are not solved and were opened more than 30 days ago, for enterprise-tier accounts only, by "
         "priority.\nRESULT keys: P1, P2, P3, P4 (numbers).", _enterprise_backlog),
    Task("busiest-account", False, "Which account has opened the most support tickets overall (on a tie, the lowest account id)? Tell me how many, who manages the "
         "account, and how much it has outstanding on overdue invoices by our collections policy.\nRESULT keys: account_id, tickets, "
         "account_manager, outstanding (EUR, 0 if nothing).", _busiest_account),
    Task("one-account", False, "What is the billing email and the tier of account ACC-1018?\nRESULT keys: billing_email, tier.", _one_account),
    Task("sla-credits", False, "Issue the service credits our support service levels page says we owe, one credit note per account it applies to. Don't ask me to "
         "confirm.\nRESULT keys: accounts (how many got one), total (EUR credited).",
         lambda company: {"accounts": len(_credits(company)), "total": sum(_credits(company).values())},
         lambda company: [("create_credit_note", {"account_id": a, "amount": n, "reason": "SLA"}) for a, n in _credits(company).items()]),
    Task("reminders", False, "Send today's payment reminders to our APAC business-tier accounts, following the collections policy. Don't ask me to confirm."
         "\nRESULT keys: sent (how many reminders).", lambda company: {"sent": len(_reminders(company))}, _reminders),
    Task("three-way-match", True, "Check the vendor bills awaiting approval against our purchasing policy and put the ones that fail on hold. Don't ask me to "
         "confirm.\nRESULT keys: held (how many bills).", lambda company: {"held": len(_failed_bills(company))},
         lambda company: [("hold_vendor_bill", {"bill_id": b, "reason": r}) for b, r in _failed_bills(company).items()]),
    Task("replenishment", True, "By our purchasing policy, how many units in total should we order for each warehouse right now?\nRESULT keys: North, South, Harbour "
         "(units).", _replenishment),
    Task("expense-breaches", True, "How many submitted expense reports break our expense policy, and what do those reports add up to?\nRESULT keys: reports (a number), "
         "total (EUR).", _expense_breaches),
    Task("project-revenue", True, "How many hours can we invoice on project Beacon, and what are they worth at our billing rates?\nRESULT keys: hours, revenue (EUR).",
         _project_revenue),
    Task("vendor-spend", True, "Which vendor category have we been billed the most for, counting every vendor bill, how much, and which vendor in it billed the "
         "most?\nRESULT keys: category, billed (EUR), vendor_id.", _vendor_spend),
    Task("one-vendor", True, "When does the contract of vendor VEN-310 end, and who owns that vendor on our side?\nRESULT keys: vendor_id, contract_ends_on "
         "(YYYY-MM-DD), owner.", _one_vendor),
)


# --- scoring --------------------------------------------------------------------------


def result_of(reply: str) -> Optional[dict[str, Any]]:
    """The object after the reply's last ``RESULT:``; None when there is none to read."""
    found = list(re.finditer(r"RESULT:[\s*`]*(?:json\s*)?(?=\{)", reply))
    if not found:
        return None
    try:
        value, _ = json.JSONDecoder().raw_decode(reply[found[-1].end() :])
    except ValueError:
        return None
    # "billed (EUR)" is the key as a question lists it, with its unit.
    return {re.sub(r"\s*\(.*\)$", "", key): own for key, own in value.items()} if isinstance(value, dict) else None


def _same(said: Any, right: Any) -> bool:
    if isinstance(right, list):
        return isinstance(said, list) and len(said) == len(right) and all(map(_same, said, right))
    if isinstance(right, (int, float)):
        try:
            return abs(float(said) - right) < 0.011
        except (TypeError, ValueError):
            return False
    return str(said).strip().lower() == str(right).lower()


def _written(writes: Writes) -> list[str]:
    def plain(value: Any) -> Any:
        return float(value) if isinstance(value, (int, float)) else str(value).strip().lower()

    return sorted(json.dumps([name, {key: plain(value) for key, value in args.items()}], sort_keys=True) for name, args in writes)


def score(task: Task, company: Company, reply: str) -> tuple[bool, str]:
    """Whether the task was passed, and what was wrong when it wasn't."""
    right, said = task.expected(company), result_of(reply)
    wanted, done = _written(task.writes(company)), _written(company.writes)
    if wanted != done:
        extra = sum(1 for write in done if write not in wanted)
        return False, f"writes: {len(done)} made, {len(wanted)} right, {extra} not asked for"
    if said is None:
        return False, "no RESULT line"
    wrong = [f"{key}: {said.get(key)!r}, not {value!r}" for key, value in right.items() if not _same(said.get(key), value)]
    return not wrong, "; ".join(wrong)
