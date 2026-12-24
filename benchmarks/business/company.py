"""A made-up company's records, the same at every run for a seed.

Two halves that share nothing but the wiki. ``sales`` (accounts, invoices, payments,
tickets) is what the development tasks ask about; ``operations`` (purchase orders,
receipts, vendor bills, stock, expenses, timesheets) is what the held-out ones do.
Amounts are in EUR, held in cents here and shown with two decimals.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

TODAY = date(2026, 6, 30)

_WORDS = (
    "Alder Basalt Cobalt Delta Ember Fjord Garnet Harbor Indigo Juniper Krill Lumen Mistral Nimbus Onyx "
    "Pioneer Quartz Rowan Sierra Tundra Umbra Vertex Willow Xenon Yarrow Zephyr"
).split()
_KINDS = ("Logistics", "Foods", "Health", "Energy", "Retail", "Systems", "Partners", "Labs")
_PEOPLE = (
    "Ana Ruiz", "Ben Okafor", "Chloe Martin", "Dario Conti", "Elif Kaya", "Farah Aziz", "Goran Petrov",
    "Hana Sato", "Ivo Novak", "Julia Lindqvist", "Kofi Mensah", "Lena Vogel",
)
_REMARKS = (
    "Agreed on the quarterly call; see the contract folder for the signed copy.",
    "Billing contact changed in spring, the old address still forwards.",
    "Asked for the document again, sent by the portal and by mail.",
    "Imported from the previous system; the reference was kept as it was.",
)


def euros(cents: int) -> float:
    return round(cents / 100, 2)


def day(value: date) -> str:
    return value.isoformat()


@dataclass
class Company:
    """Every list of records by name, the wiki, and what tools wrote during a task."""

    records: dict[str, list[dict[str, Any]]]
    wiki: dict[str, dict[str, str]]
    writes: list[tuple[str, dict[str, Any]]] = field(default_factory=list)

    def by_id(self, name: str, key: str = "id") -> dict[str, dict[str, Any]]:
        return {row[key]: row for row in self.records[name]}


def _names(rng: random.Random, count: int) -> list[str]:
    every = [f"{word} {kind}" for word in _WORDS for kind in _KINDS]
    return rng.sample(every, count)


def _sales(rng: random.Random, scale: int) -> dict[str, list[dict[str, Any]]]:
    accounts, invoices, payments, tickets = [], [], [], []
    for index, name in enumerate(_names(rng, 72)):
        accounts.append({
            "id": f"ACC-{1001 + index}", "name": name,
            "region": rng.choice(("EMEA", "EMEA", "AMER", "APAC")),
            "tier": rng.choice(("enterprise", "business", "business", "starter")),
            "account_manager": rng.choice(_PEOPLE), "status": "active" if rng.random() < 0.92 else "churned",
            "billing_email": f"billing@{name.lower().replace(' ', '-')}.example",
            "address": {"city": rng.choice(("Berlin", "Lyon", "Porto", "Austin", "Osaka")), "postcode": str(rng.randint(10000, 99999))},
            "remarks": rng.choice(_REMARKS),
        })
    for index in range(410 * scale):
        account = rng.choice(accounts)
        issued = TODAY - timedelta(days=rng.randint(3, 240))
        due = issued + timedelta(days=rng.choice((15, 30, 45)))
        amount = rng.randint(12_000, 940_000)
        status = "open" if rng.random() < 0.42 else "paid"
        if rng.random() < 0.06:
            status = "void"
        invoice = {
            "id": f"INV-{20001 + index}", "account_id": account["id"], "issued_on": day(issued), "due_on": day(due),
            "amount": euros(amount), "currency": "EUR", "status": status, "disputed": status == "open" and rng.random() < 0.12,
            "lines": [{"sku": f"SKU-{rng.randint(100, 180)}", "quantity": rng.randint(1, 40)} for _ in range(rng.randint(1, 3))],
            "purchase_reference": f"PR-{rng.randint(10_000, 99_999)}", "remarks": rng.choice(_REMARKS),
        }
        invoices.append(invoice)
        parts = []
        if status == "paid":
            parts = [amount] if rng.random() < 0.8 else [amount // 2, amount - amount // 2]
        elif status == "open" and rng.random() < 0.3:
            parts = [amount * rng.randint(10, 70) // 100]
        for part in parts:
            payments.append({
                "id": "", "invoice_id": invoice["id"], "account_id": account["id"], "amount": euros(part),
                "received_on": day(min(TODAY, issued + timedelta(days=rng.randint(2, 60)))),
                "method": rng.choice(("transfer", "card", "direct_debit")), "status": "settled" if rng.random() < 0.94 or status == "paid" else "failed",
                "bank_reference": f"SEPA-{rng.randint(10**9, 10**10)}",
            })
    rng.shuffle(payments)
    for index, payment in enumerate(payments):
        payment["id"] = f"PAY-{50001 + index}"
    for index in range(340 * scale):
        opened = TODAY - timedelta(days=rng.randint(0, 120))
        status = rng.choice(("open", "pending", "solved", "solved", "solved"))
        priority = rng.choice(("P1", "P2", "P2", "P3", "P3", "P4"))
        tickets.append({
            "id": f"TCK-{7001 + index}", "account_id": rng.choice(accounts)["id"], "subject": rng.choice(
                ("Export fails", "Login loop", "Wrong total on invoice", "Slow dashboard", "Webhook retries", "Missing rows")),
            "priority": priority, "status": status, "opened_on": day(opened),
            "first_response_hours": rng.choice((1, 2, 3, 5, 7, 9, 14, 26, 50)), "assignee": rng.choice(_PEOPLE),
            "tags": rng.sample(("billing", "api", "ui", "data", "auth"), 2), "remarks": rng.choice(_REMARKS),
        })
    return {"accounts": accounts, "invoices": invoices, "payments": payments, "tickets": tickets}


def _operations(rng: random.Random, scale: int) -> dict[str, list[dict[str, Any]]]:
    vendors, orders, receipts, bills, stock, employees, expenses, timesheets = [], [], [], [], [], [], [], []
    for index, name in enumerate(_names(rng, 48)):
        vendors.append({
            "id": f"VEN-{301 + index}", "name": name, "category": rng.choice(("hardware", "software", "facilities", "travel", "services")),
            "contract_ends_on": day(TODAY + timedelta(days=rng.randint(-60, 500))), "owner": rng.choice(_PEOPLE),
            "approved": rng.random() < 0.9, "remarks": rng.choice(_REMARKS),
        })
    warehouses = ("North", "South", "Harbour")
    for index in range(170):
        stock.append({
            "sku": f"SKU-{1000 + index}", "warehouse": rng.choice(warehouses), "on_hand": rng.randint(0, 400),
            "reserved": rng.randint(0, 60), "reorder_point": rng.randint(40, 180), "target_level": rng.randint(200, 500),
            "unit_cost": euros(rng.randint(90, 9000)), "counted_on": day(TODAY - timedelta(days=rng.randint(1, 60))), "remarks": rng.choice(_REMARKS),
        })
    for index in range(230 * scale):
        vendor, item = rng.choice(vendors), rng.choice(stock)
        quantity, price = rng.randint(5, 300), rng.randint(90, 9000)
        ordered = TODAY - timedelta(days=rng.randint(2, 170))
        status = rng.choice(("open", "received", "received", "received", "cancelled"))
        order = {
            "id": f"PO-{8001 + index}", "vendor_id": vendor["id"], "sku": item["sku"], "quantity": quantity, "unit_price": euros(price),
            "ordered_on": day(ordered), "status": status, "requested_by": rng.choice(_PEOPLE), "remarks": rng.choice(_REMARKS),
        }
        orders.append(order)
        if status != "received":
            continue
        got = quantity if rng.random() < 0.8 else max(1, quantity - rng.randint(1, 20))
        cut = got if rng.random() < 0.7 else got // 2
        for part in filter(None, (cut, got - cut)):
            receipts.append({"id": "", "order_id": order["id"], "quantity": part, "received_on": day(min(TODAY, ordered + timedelta(days=rng.randint(3, 40)))), "dock": rng.choice(warehouses)})
        billed, billed_price = got, price
        slip = rng.random()
        if slip < 0.12:
            billed = got + rng.randint(1, 15)
        elif slip < 0.2:
            billed_price = price + rng.randint(20, 400)
        bills.append({
            "id": "", "order_id": order["id"], "vendor_id": vendor["id"], "quantity": billed, "unit_price": euros(billed_price),
            "total": euros(billed * billed_price), "billed_on": day(min(TODAY, ordered + timedelta(days=rng.randint(5, 60)))),
            "status": rng.choice(("awaiting_approval", "awaiting_approval", "paid")), "remarks": rng.choice(_REMARKS),
        })
    for rows, prefix, start in ((receipts, "RCV", 4001), (bills, "BILL", 6001)):
        rng.shuffle(rows)
        for index, row in enumerate(rows):
            row["id"] = f"{prefix}-{start + index}"
    grades = {"junior": 6500, "senior": 9800, "principal": 14500}
    for index in range(44):
        employees.append({
            "id": f"EMP-{101 + index}", "name": f"{rng.choice(_PEOPLE).split()[0]} {rng.choice(_WORDS)}",
            "department": rng.choice(("Sales", "Delivery", "Delivery", "Finance", "Support")), "grade": rng.choice(tuple(grades)),
            "remarks": rng.choice(_REMARKS),
        })
    for index in range(130 * scale):
        lines = [
            {"category": rng.choice(("meal", "hotel", "taxi", "flight")), "amount": euros(rng.randint(800, 32000)), "receipt": rng.random() < 0.88}
            for _ in range(rng.randint(2, 5))
        ]
        expenses.append({
            "id": f"EXP-{9001 + index}", "employee_id": rng.choice(employees)["id"], "submitted_on": day(TODAY - timedelta(days=rng.randint(1, 100))),
            "status": rng.choice(("submitted", "submitted", "approved")), "total": round(sum(line["amount"] for line in lines), 2), "lines": lines,
        })
    projects = ("Atlas", "Beacon", "Comet", "Dune")
    for index in range(460 * scale):
        timesheets.append({
            "id": f"TS-{30001 + index}", "employee_id": rng.choice(employees)["id"], "project": rng.choice(projects),
            "worked_on": day(TODAY - timedelta(days=rng.randint(0, 90))), "hours": rng.choice((2, 3.5, 4, 6, 7.5, 8)),
            "billable": rng.random() < 0.75, "approved": rng.random() < 0.85,
        })
    return {
        "vendors": vendors, "purchase_orders": orders, "receipts": receipts, "vendor_bills": bills, "stock": stock,
        "employees": employees, "expense_reports": expenses, "timesheets": timesheets,
    }


_WIKI = {
    "collections-policy": {
        "title": "Collections policy",
        "body": "An invoice is overdue when its status is open and its due date is before today. The amount outstanding is the invoice "
        "amount less its settled payments; failed payments do not count. A disputed invoice is never chased: leave it out of every "
        "reminder.\n\nReminders by days overdue: 1 to 30 days, level 1. 31 to 60 days, level 2. More than 60 days, level 3. "
        "Accounts with status churned go to the agency instead and get no reminder.",
    },
    "support-sla": {
        "title": "Support service levels",
        "body": "First response targets in hours. Enterprise: P1 2, P2 8, P3 24, P4 48. Business: P1 4, P2 12, P3 48, P4 72. Starter has "
        "no committed response time. A ticket breaches its service level when its first response took longer than the target.\n\n"
        "Service credit: an active enterprise account with three or more breached tickets opened in the last 90 days gets a credit note of 250.00 EUR "
        "per breached ticket, up to 1,000.00 EUR per account. The reason on the note is SLA.",
    },
    "expense-policy": {
        "title": "Expense policy",
        "body": "Limits per line: meal 60.00, taxi 80.00, hotel 220.00, flight no limit. Every line over 25.00 needs a receipt. A report "
        "breaks the policy when any of its lines is over its limit or lacks a receipt it needs. Approved reports are closed and are not "
        "checked again.",
    },
    "purchasing-policy": {
        "title": "Purchasing policy",
        "body": "Three-way match: a vendor bill may be paid only when its quantity is no more than the quantity received on its order (all "
        "receipts added up) and its unit price is no more than the order's. A bill that fails either check and still awaits approval is put on "
        "hold; the reason is quantity, price, or both. Paid bills are handled by audit, not here.\n\n"
        "Replenishment: available stock is on hand less reserved plus what is still to come on open orders for that SKU. When available "
        "stock is below the reorder point, order up to the target level.",
    },
    "billing-rates": {
        "title": "Billing rates",
        "body": "Hourly rates to clients: junior 65.00, senior 98.00, principal 145.00. Only time that is billable and approved is invoiced.",
    },
    "travel-tips": {"title": "Travel tips", "body": "Book early. Trains are preferred under four hours."},
    "brand-voice": {"title": "Brand voice", "body": "Short sentences. Say what happened, then what comes next."},
}


def company(seed: int, scale: int = 1) -> Company:
    """``scale`` times the invoices, tickets, orders, reports and timesheets; the same accounts,
    vendors, stock and people."""
    rng = random.Random(seed)
    return Company(records={**_sales(rng, scale), **_operations(rng, scale)}, wiki=_WIKI)
