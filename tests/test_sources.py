"""Sources: what a tool found gets a number the model cites with, the same number for the
same source all conversation long, and the records go out on the call's event."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest
from google.adk.events import Event, EventActions
from google.adk.sessions.state import State
from google.genai import types

from harness import wire_names
from harness.plugins import SourcesPlugin
from harness.sources import (
    CITE_INSTRUCTION,
    CITE_KEY,
    Source,
    SourceDraft,
    ToolCall,
    check_markers,
    find_markers,
    parse_source,
)


def _web(call: ToolCall) -> list[SourceDraft]:
    if call.name != "search":
        return []
    return [SourceDraft(kind="web", title=hit["title"], url=hit["url"], snippet=hit.get("text")) for hit in call.result["hits"]]


def _files(call: ToolCall) -> list[SourceDraft]:
    if call.name != "mcp_drive__find":
        return []
    return [SourceDraft(kind="file", title="Plan.pdf", file_ref="drive:42", page=3)]


def _broken(call: ToolCall) -> list[SourceDraft]:
    raise KeyError("hits")


class _Session:
    def __init__(self) -> None:
        self.state: dict[str, Any] = {}


class _ToolContext:
    def __init__(self, session: _Session, call_id: str, invocation_id: str = "inv-1") -> None:
        self.function_call_id = call_id
        self.invocation_id = invocation_id
        self.actions = EventActions()
        self.state = State(value=session.state, delta=self.actions.state_delta)


def _call(plugin: SourcesPlugin, session: _Session, name: str, result: dict, call_id: str, invocation_id: str = "inv-1") -> dict:
    context = _ToolContext(session, call_id, invocation_id)
    returned = asyncio.run(
        plugin.after_tool_callback(tool=SimpleNamespace(name=name), tool_args={}, tool_context=context, result=result)
    )
    assert returned is None
    return result


def _hits(*urls: str) -> dict:
    return {"hits": [{"title": f"Page {url[-1]}", "url": url, "text": "passage"} for url in urls]}


def _response_event(*call_ids: str, invocation_id: str = "inv-1") -> Event:
    parts = [types.Part(function_response=types.FunctionResponse(id=call_id, name="search", response={})) for call_id in call_ids]
    return Event(invocation_id=invocation_id, author="agent", content=types.Content(role="user", parts=parts))


def _on_event(plugin: SourcesPlugin, session: _Session, event: Event, invocation_id: str = "inv-1") -> Event:
    context = SimpleNamespace(invocation_id=invocation_id, session=session)
    assert asyncio.run(plugin.on_event_callback(invocation_context=context, event=event)) is None
    return event


def test_each_source_gets_a_number_put_first_in_the_result():
    session = _Session()
    plugin = SourcesPlugin([_web])
    result = _call(plugin, session, "search", _hits("https://a.test/1", "https://b.test/2"), "c1")
    assert list(result)[0] == CITE_KEY
    assert result[CITE_KEY] == [{"n": 1, "title": "Page 1"}, {"n": 2, "title": "Page 2"}]
    assert result["hits"][0]["url"] == "https://a.test/1"


def test_the_same_source_keeps_its_number_across_calls_and_turns():
    session = _Session()
    plugin = SourcesPlugin([_web])
    _call(plugin, session, "search", _hits("https://a.test/1"), "c1", "inv-1")
    again = _call(plugin, session, "search", _hits("https://b.test/2", "HTTPS://A.test/1/#top"), "c2", "inv-2")
    assert [entry["n"] for entry in again[CITE_KEY]] == [2, 1]


def test_numbers_survive_a_new_plugin_reading_the_saved_state():
    session = _Session()
    _call(SourcesPlugin([_web]), session, "search", _hits("https://a.test/1", "https://b.test/2"), "c1")
    saved = _Session()
    saved.state.update(session.state)
    result = _call(SourcesPlugin([_web]), saved, "search", _hits("https://b.test/2", "https://c.test/3"), "c9", "inv-7")
    assert [entry["n"] for entry in result[CITE_KEY]] == [2, 3]


def test_a_file_source_is_told_apart_by_its_page_and_says_it():
    session = _Session()
    plugin = SourcesPlugin([_files])
    result = _call(plugin, session, "mcp_drive__find", {"content": [{"type": "text", "text": "found"}]}, "c1")
    assert result[CITE_KEY] == [{"n": 1, "title": "Plan.pdf", "page": 3}]
    assert result["content"] == [{"type": "text", "text": "found"}]


def test_a_tool_without_sources_and_a_failing_extractor_leave_the_result_alone():
    session = _Session()
    plugin = SourcesPlugin([_broken, _web])
    untouched = _call(plugin, session, "other", {"ok": True}, "c1")
    assert untouched == {"ok": True}
    found = _call(plugin, session, "search", _hits("https://a.test/1"), "c2")
    assert found[CITE_KEY] == [{"n": 1, "title": "Page 1"}]


def test_a_result_that_is_not_a_dict_is_left_alone():
    session = _Session()
    plugin = SourcesPlugin([lambda call: [SourceDraft(kind="web", title="A", url="https://a.test/")]])
    context = _ToolContext(session, "c1")
    returned = asyncio.run(plugin.after_tool_callback(tool=SimpleNamespace(name="t"), tool_args={}, tool_context=context, result="text"))
    assert returned is None and session.state == {}


def test_the_records_go_out_on_the_calls_event_keyed_by_call_id():
    session = _Session()
    plugin = SourcesPlugin([_web])
    _call(plugin, session, "search", _hits("https://a.test/1"), "c1")
    _call(plugin, session, "search", _hits("https://b.test/2"), "c2")
    event = _on_event(plugin, session, _response_event("c1", "c2"))
    sources = event.custom_metadata[wire_names.SOURCES]
    assert sources["c1"] == [{"id": 1, "kind": "web", "title": "Page 1", "url": "https://a.test/1", "snippet": "passage"}]
    assert [record["id"] for record in sources["c2"]] == [2]
    # Sent once: a later event of the run carries nothing.
    assert _on_event(plugin, session, _response_event("c1")).custom_metadata is None


def _answer(text: str, partial: bool = False) -> Event:
    return Event(invocation_id="inv-1", author="agent", partial=partial, content=types.Content(role="model", parts=[types.Part(text=text)]))


def test_the_answer_says_which_numbers_it_cited_and_which_it_made_up():
    session = _Session()
    plugin = SourcesPlugin([_web])
    _call(plugin, session, "search", _hits("https://a.test/1", "https://b.test/2"), "c1")
    _on_event(plugin, session, _response_event("c1"))
    answer = _on_event(plugin, session, _answer("Rain [2]. Sun [1][2]. Snow [7]."))
    assert answer.custom_metadata[wire_names.CITATIONS] == {"used": [2, 1], "invented": [7]}
    assert _on_event(plugin, session, _answer("Rain [2]", partial=True)).custom_metadata is None
    assert _on_event(plugin, session, _answer("No sources here.")).custom_metadata is None


def test_markers_are_read_outside_code_and_links_only():
    text = "A [1], B [2][3].\n\n```\nx = a[4]\n```\nInline `b[5]`, link [6](https://x.test), ref [7]: not\n[10]"
    assert find_markers(text) == [1, 2, 3, 7, 10]
    check = check_markers("A [1] B [3] C [1] D [0]", known=2)
    assert check.used == [1] and check.invented == [3, 0]


def test_a_record_is_checked_where_it_comes_in():
    with pytest.raises(ValueError):
        SourceDraft(kind="web", title="A", url="javascript:alert(1)")
    with pytest.raises(ValueError):
        SourceDraft(kind="", title="A")
    with pytest.raises(ValueError):
        SourceDraft(kind="file", title="A", file_ref="x", page=0)
    assert SourceDraft(kind="web", title="  ", url="https://a.test/x").title == "https://a.test/x"
    assert len(SourceDraft(kind="web", title="A", url="https://a.test/", snippet="w " * 5000).snippet or "") <= 1000
    source = Source.of(3, SourceDraft(kind="file", title="Plan.pdf", file_ref="drive:42", page=2))
    assert parse_source(source.as_wire()) == source
    assert parse_source({"id": "3", "kind": "web", "title": "x"}) is None
    assert parse_source("not a record") is None


def test_the_instruction_teaches_the_marker_it_checks():
    assert "[1]" in CITE_INSTRUCTION and CITE_KEY in CITE_INSTRUCTION
    assert find_markers(CITE_INSTRUCTION) != []
    assert "[2 p.14]" in CITE_INSTRUCTION and 2 in find_markers(CITE_INSTRUCTION)


def test_a_marker_may_name_a_page():
    assert find_markers("Revenue fell [2 p.14], costs too [2 p. 3][5].") == [2, 2, 5]
    # Not a page: the marker is left as text.
    assert find_markers("[2 p.] [2 page 4] [2p.4] [2 p.x]") == []
    assert check_markers("[1 p.9] [4 p.2]", known=3) == check_markers("[1] [4]", known=3)


def test_code_is_found_the_way_markdown_finds_it():
    assert find_markers("``a ` [1] b`` [2]") == [2]
    assert find_markers("a ` [1] never closed [2]") == [1, 2]
    assert find_markers("[1]\n~~~~\n[2]\n~~~\n[3]\n~~~~\n[4]") == [1, 4]
    assert find_markers("[1]\n```\n[2] never closed") == [1]


def test_reading_markers_stays_linear_in_the_text():
    """Backtick runs that never close, of many lengths: each is looked up once."""
    import time

    text = "".join("`" * length + " z " for length in range(2, 400)) + "`y [1] " * 20000
    started = time.perf_counter()
    assert find_markers(text)[-1] == 1
    assert time.perf_counter() - started < 0.5


def test_an_extractor_that_returns_none_or_fails_while_read_never_costs_the_run():
    def bare_return(call: ToolCall):
        return None

    def failing_generator(call: ToolCall):
        yield SourceDraft(kind="web", title="A", url="https://a.test/")
        raise RuntimeError("half read")

    session = _Session()
    plugin = SourcesPlugin([bare_return, failing_generator, _web])
    result = _call(plugin, session, "search", _hits("https://b.test/2"), "c1")
    assert result[CITE_KEY] == [{"n": 1, "title": "Page 2"}]


def test_a_tools_own_key_of_the_same_name_is_kept():
    session = _Session()
    plugin = SourcesPlugin([_web])
    result = _call(plugin, session, "search", {CITE_KEY: "410 U.S. 113", **_hits("https://a.test/1")}, "c1")
    assert result[CITE_KEY] == "410 U.S. 113"
    sent = _on_event(plugin, session, _response_event("c1")).custom_metadata[wire_names.SOURCES]
    assert [record["id"] for record in sent["c1"]] == [1]


def test_what_counts_as_the_same_source():
    session = _Session()

    def pages(call: ToolCall) -> list[SourceDraft]:
        return [SourceDraft(kind="web", title="T", url=url, page=page) for url, page in call.result["pages"]]

    plugin = SourcesPlugin([pages])
    result = _call(plugin, session, "t", {"pages": [
        ("https://a.test/doc.pdf", 2),
        ("https://a.test/doc.pdf", 7),
        ("https://A.test:443/doc.pdf#x", 2),
        ("https://a.test/q?b=2&a=1", None),
        ("https://a.test/q/?a=1&b=2", None),
        ("http://a.test:8080/q?a=1&b=2", None),
    ]}, "c1")
    assert [entry["n"] for entry in result[CITE_KEY]] == [1, 2, 3, 4]


def test_the_numbers_key_passes_a_state_schema_check():
    assert ":" in wire_names.SOURCE_KEYS


def test_a_run_that_fails_leaves_nothing_behind():
    session = _Session()
    plugin = SourcesPlugin([_web])
    _call(plugin, session, "search", _hits("https://a.test/1"), "c1", "inv-9")
    context = SimpleNamespace(invocation_id="inv-9", session=session)
    asyncio.run(plugin.on_run_error_callback(invocation_context=context, error=RuntimeError("x")))
    _call(plugin, session, "search", _hits("https://a.test/1"), "c2", "inv-10")
    _on_event(plugin, session, _response_event("c2", invocation_id="inv-10"), "inv-10")
    assert plugin._found == {}


def test_markers_stand_after_words_and_in_languages_without_spaces():
    assert find_markers("Rain is wet[1]. In 2024[2]. 下雨[3]。 See [docs][4] and [5][6].\n\n[4]: https://x.test") == [1, 2, 3, 5, 6]
    assert find_markers("a ` stray\n\nlater [1] and ` another") == [1]


def test_a_record_page_is_a_whole_number_and_a_long_address_title_is_cut():
    with pytest.raises(ValueError):
        SourceDraft(kind="file", title="A", file_ref="x", page=2.5)  # type: ignore[arg-type]
    assert len(SourceDraft(kind="web", title="", url="https://a.test/" + "p" * 500).title) == 300


def test_an_address_with_an_impossible_port_is_refused_where_it_is_made():
    with pytest.raises(ValueError):
        SourceDraft(kind="web", title="A", url="https://a.test:99999/")


def test_a_failure_while_numbering_never_costs_the_call(monkeypatch):
    import harness.plugins.sources as plugin_module

    def broken(state, drafts):
        raise ValueError("bad")

    monkeypatch.setattr(plugin_module, "number", broken)
    session = _Session()
    result = _call(SourcesPlugin([_web]), session, "search", _hits("https://a.test/1"), "c1")
    assert CITE_KEY not in result
