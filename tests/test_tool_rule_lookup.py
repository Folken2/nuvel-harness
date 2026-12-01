"""A tool call's price rule comes from the product's prices, through ``Prices.tool_rule``."""

import asyncio
from datetime import datetime, timezone
from decimal import Decimal as D
from types import SimpleNamespace

from harness.billing import ToolRule
from harness.ledger.tool_entries import ToolPriced, price_tool
from harness.ledger.tool_identity import identify
import pytest

from harness.ledger.tool_meter import RuleUnreadable, rule_for, unreadable_rule

NOW = datetime(2026, 3, 10, tzinfo=timezone.utc)
TOOL = identify("mcp_tracker__create_issue")


class Prices:
    def __init__(self, rule=None, error=None):
        self.rule, self.error, self.asked = rule, error, []

    async def tool_rule(self, sku, at):
        self.asked.append((sku, at))
        if self.error:
            raise self.error
        return self.rule


def lookup(catalogue):
    return asyncio.run(rule_for(SimpleNamespace(catalogue=catalogue), TOOL, NOW))


def test_the_rule_is_asked_for_by_the_tools_billing_sku():
    rule = ToolRule(sku="mcp:tracker:*", rate_usd=D("0.5"))
    prices = Prices(rule)
    assert lookup(prices) is rule
    assert prices.asked == [("mcp:tracker:create_issue", NOW)]


class PricesWithoutRules:
    """A product's prices from before tool rules: no ``tool_rule`` at all."""

    async def web_search_rate(self, model):
        return None


def test_prices_without_tool_rule_price_every_call_as_before():
    assert lookup(PricesWithoutRules()) is None
    assert price_tool(None) == ToolPriced(cost_usd=D(0), source="free")


def test_no_prices_no_rule_or_a_rule_out_of_its_dates_is_none():
    assert lookup(None) is None
    assert lookup(Prices(None)) is None
    expired = ToolRule(sku="mcp:tracker:create_issue", rate_usd=D("1"), effective_to=datetime(2026, 1, 1, tzinfo=timezone.utc))
    assert lookup(Prices(expired)) is None


def test_a_rule_that_cannot_be_read_is_flagged_not_free():
    with pytest.raises(RuleUnreadable):
        lookup(Prices(error=RuntimeError("no table")))
    priced = unreadable_rule()
    assert (priced.cost_usd, priced.source, priced.pricing_missing, priced.missing) == (0, "unknown", True, ("toolRule",))
