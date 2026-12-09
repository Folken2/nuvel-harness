"""A described tool's declaration: its ``Args:`` entries in its schema, the same at every
model call, described once, and each caller's own copy."""

from __future__ import annotations

from typing import Annotated, Literal, Optional

import pytest
from google.adk.tools import FunctionTool
from google.genai import types
from pydantic import Field

from harness.tools import described
from harness.tools.described import DescribedLongRunningTool, DescribedTool


def find_records(query: str, kind: Literal["note", "task"] = "note", limit: Annotated[int, Field(ge=1, le=50)] = 10) -> dict:
    """Finds the person's records.

    Use it before answering anything about their notes or tasks.

    Args:
        query: What to look for, in the person's words.
        kind: Which records to search.
        limit: How many to return at most.
    """
    return {}


def ask_later(question: str) -> Optional[dict]:
    """Asks and waits.

    Args:
        question: What to ask.
    """
    return None


@pytest.fixture
def describes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The name of each declaration described, in order."""
    seen: list[str] = []
    real = described.describe

    def counting(declaration: types.FunctionDeclaration) -> types.FunctionDeclaration:
        seen.append(declaration.name or "")
        return real(declaration)

    monkeypatch.setattr(described, "describe", counting)
    return seen


def _properties(declaration: Optional[types.FunctionDeclaration]) -> dict:
    assert declaration is not None and isinstance(declaration.parameters_json_schema, dict)
    return declaration.parameters_json_schema["properties"]


def test_the_args_entries_are_in_the_schema_and_out_of_the_description():
    declaration = DescribedTool(find_records)._get_declaration()
    assert declaration is not None
    assert declaration.description == "Finds the person's records.\n\nUse it before answering anything about their notes or tasks."
    properties = _properties(declaration)
    assert properties["query"]["description"] == "What to look for, in the person's words."
    assert properties["kind"]["enum"] == ["note", "task"] and properties["limit"]["maximum"] == 50


def test_a_tool_is_described_once_however_often_it_is_declared(describes: list[str]):
    for tool in (DescribedTool(find_records), DescribedLongRunningTool(ask_later)):
        first = tool._get_declaration()
        assert all(tool._get_declaration() == first for _ in range(5))
    assert describes == ["find_records", "ask_later"]
    # Another tool of the same function keeps its own.
    assert DescribedTool(find_records)._get_declaration() is not None and len(describes) == 3


def test_each_caller_gets_its_own_copy_to_change():
    tool = DescribedTool(find_records)
    mine = tool._get_declaration()
    assert mine is not None
    # As a toolset does with its prefix, and a plugin that adds a field to every tool.
    mine.name = "prefixed_find_records"
    mine.description = "changed"
    _properties(mine)["added"] = {"type": "string"}
    _properties(mine)["query"]["description"] = "changed"
    fresh = tool._get_declaration()
    assert fresh is not None and fresh is not mine
    assert fresh.name == "find_records" and fresh.description != "changed"
    assert "added" not in _properties(fresh)
    assert _properties(fresh)["query"]["description"] == "What to look for, in the person's words."


def test_a_tool_adk_declares_differently_is_described_again(monkeypatch: pytest.MonkeyPatch, describes: list[str]):
    tool = DescribedTool(find_records)
    before = tool._get_declaration()
    real = FunctionTool._get_declaration

    def another(self: FunctionTool) -> Optional[types.FunctionDeclaration]:
        declaration = real(self)
        assert declaration is not None
        declaration.description = "Finds records, the new way.\n\nArgs:\n    query: The new wording."
        return declaration

    # Whatever makes ADK answer differently (a setting of its own, an upgrade): what the
    # harness keeps is checked against ADK's answer at every call, never against a guess
    # at what that answer depends on.
    monkeypatch.setattr(FunctionTool, "_get_declaration", another)
    after = tool._get_declaration()
    assert before is not None and after is not None
    assert after.description == "Finds records, the new way."
    assert _properties(after)["query"]["description"] == "The new wording."
    assert tool._get_declaration() == after
    assert describes == ["find_records", "find_records"]


def test_a_tool_with_no_function_has_no_declaration():
    tool = DescribedTool(find_records)
    tool.func = None  # type: ignore[assignment]
    assert tool._get_declaration() is None


def test_clean_schema_strips_json_schema_boilerplate_without_losing_constraints():
    raw = {
        "$schema": "http://json-schema.org/draft-07/schema#",
        "title": "SearchParams",
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {"title": "Query", "type": "string", "description": "Text to match."},
            "status": {"title": "Status", "type": "string", "enum": ["open", "closed"]},
            "limit": {"title": "Limit", "anyOf": [{"type": "integer", "maximum": 50}, {"type": "null"}], "default": None},
        },
        "required": ["query"],
    }
    cleaned = described.clean_schema(raw)
    assert "$schema" not in cleaned and "title" not in cleaned
    assert cleaned["additionalProperties"] is False and cleaned["required"] == ["query"]
    assert cleaned["properties"]["query"] == {"type": "string", "description": "Text to match."}
    assert cleaned["properties"]["status"] == {"type": "string", "enum": ["open", "closed"]}
    assert cleaned["properties"]["limit"] == {"type": "integer", "maximum": 50}


def test_timed_tool_cleans_and_caches_its_declaration_while_prefixing_stays_isolated():
    from google.adk.tools.base_tool import BaseTool

    from harness.tools.user_tools.timed_tool import TimedTool
    from harness.tools.user_tools.unavailable import UnavailableTools

    calls = 0

    class FakeMcp(BaseTool):
        def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
            nonlocal calls
            calls += 1
            return types.FunctionDeclaration(
                name=self.name,
                description=self.description,
                parameters_json_schema={
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "title": "Args",
                    "type": "object",
                    "properties": {"id": {"title": "Id", "type": "string", "description": "Record id."}},
                },
            )

    timed = TimedTool(FakeMcp(name="get_item", description="Gets one item."), "crm", UnavailableTools(), call_timeout_seconds=5)
    first = timed._get_declaration()
    second = timed._get_declaration()
    assert calls == 1 and first is not None and second is not None and first is not second
    first.name = "mcp_crm__get_item"
    assert second.name == "get_item"
    assert isinstance(second.parameters_json_schema, dict)
    assert "$schema" not in second.parameters_json_schema and "title" not in second.parameters_json_schema
    assert second.parameters_json_schema["properties"]["id"] == {"type": "string", "description": "Record id."}
