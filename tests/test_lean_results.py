"""Tool results sent as the text their tools wrote: what goes, what stays, and that the
client only does it where a product asks."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import litellm
import pytest
from google.adk.models import LlmRequest, lite_llm
from google.adk.models.lite_llm import LiteLlm
from google.genai import types

from harness.context.lean_results import STRUCTURED_HEADING, lean_text, lean_tool_messages
from harness.once_per_text import OncePerText
from harness.routing import retry_policy
from harness.routing.client import ClientSettings, KeyedLiteLLMClient


def _as_adk_writes(result: Any) -> str:
    """A result as ADK's LiteLLM adapter puts it in a tool message."""
    return json.dumps(result, ensure_ascii=False)


def _mcp(*texts: str, **more: Any) -> dict[str, Any]:
    return {"content": [{"type": "text", "text": text} for text in texts], **more, "isError": False}


def _leaned(result: Any) -> str:
    return lean_text(_as_adk_writes(result))


ROWS = {"rows": [{"id": 1, "name": 'Ana "A" López'}, {"id": 2, "name": "Bo"}], "next": None}
PRETTY = json.dumps(ROWS, indent=2, ensure_ascii=False)


# --- what a result leans to ------------------------------------------------------------


def test_an_mcp_result_that_is_only_text_goes_as_that_text():
    text = 'line one\n\tsaid "two"\n{"not": "reformatted"}  \n'
    assert _leaned(_mcp(text)) == text
    # The envelope held it escaped: every quote and line break cost a character more.
    assert len(_leaned(_mcp(text))) < len(text.encode("unicode_escape")) < len(_as_adk_writes(_mcp(text)))


def test_several_text_items_go_one_after_another():
    assert _leaned(_mcp("first", "second\n", "third")) == "first\n\nsecond\n\n\nthird"


def test_structured_content_the_text_already_says_goes_once():
    for text in (PRETTY, json.dumps(ROWS), json.dumps(ROWS, sort_keys=True, separators=(",", ":"))):
        # The tool's own JSON reaches the model as the tool wrote it, never reformatted.
        assert _leaned(_mcp(text, structuredContent=ROWS)) == text


def test_structured_content_the_text_does_not_say_stays_after_it():
    sent = _leaned(_mcp("2 rows found.", structuredContent=ROWS))
    assert sent.startswith("2 rows found.\n\n" + STRUCTURED_HEADING)
    assert json.loads(sent.split(STRUCTURED_HEADING, 1)[1]) == ROWS
    # One value apart is not the same data.
    other = {**ROWS, "next": "page-2"}
    assert STRUCTURED_HEADING in _leaned(_mcp(PRETTY, structuredContent=other))
    # With no text at all, the data is the result.
    assert json.loads(_leaned({"content": [], "structuredContent": ROWS, "isError": False})) == ROWS


def test_an_answer_wrapped_in_result_is_said_by_its_text():
    assert _leaned(_mcp("Paris", structuredContent={"result": "Paris"})) == "Paris"
    assert _leaned(_mcp("42", structuredContent={"result": 42})) == "42"
    assert _leaned(_mcp("true", structuredContent={"result": True})) == "true"
    assert _leaned(_mcp(PRETTY, structuredContent={"result": ROWS})) == PRETTY
    # A list answered one item for each element.
    assert _leaned(_mcp("a", "b", structuredContent={"result": ["a", "b"]})) == "a\n\nb"
    assert _leaned(_mcp('{"id": 1}', '{"id": 2}', structuredContent={"result": [{"id": 1}, {"id": 2}]})) == (
        '{"id": 1}\n\n{"id": 2}'
    )
    # A list one element longer than its text says more than the text does.
    assert STRUCTURED_HEADING in _leaned(_mcp("a", "b", structuredContent={"result": ["a", "b", "c"]}))


def test_a_number_is_not_taken_for_a_truth_value_or_another_number():
    for text, structured in (("1", {"result": True}), ("true", {"result": 1}), ('{"n": 1}', {"n": 1.5})):
        assert STRUCTURED_HEADING in _leaned(_mcp(text, structuredContent=structured))
    # 1 and 1.0 are written differently, so they are told apart too: nothing is assumed.
    assert STRUCTURED_HEADING in _leaned(_mcp('{"n": 1}', structuredContent={"n": 1.0}))


def test_an_error_keeps_its_envelope_so_the_model_sees_it_failed():
    failed = {"content": [{"type": "text", "text": "no such record"}], "isError": True}
    sent = _leaned(failed)
    assert json.loads(sent) == failed and '"isError":true' in sent


def test_anything_but_plain_text_keeps_its_envelope():
    picture = {"type": "image", "data": "aGk=", "mimeType": "image/png"}
    annotated = {"type": "text", "text": "for the person", "annotations": {"audience": ["user"]}}
    extra = {"content": [{"type": "text", "text": "hi"}], "meta": {"trace": "t1"}, "isError": False}
    for result in (
        {"content": [{"type": "text", "text": "see"}, picture], "isError": False},
        {"content": [annotated], "isError": False},
        {"content": [{"type": "text", "text": 7}], "isError": False},
        {"content": "not a list"},
        extra,
    ):
        assert json.loads(_leaned(result)) == result


def test_a_plain_answer_goes_without_its_wrapper_and_other_results_as_tight_json():
    assert _leaned({"result": "Saved as notes.md.\nNothing else changed."}) == "Saved as notes.md.\nNothing else changed."
    result = {"status": "ok", "files": [{"name": "a b.txt", "bytes": 12}], "note": "x, y: z"}
    sent = _leaned(result)
    assert json.loads(sent) == result
    assert sent == '{"status":"ok","files":[{"name":"a b.txt","bytes":12}],"note":"x, y: z"}'
    # A result that isn't one text keeps its wrapper.
    assert _leaned({"result": ["a", "b"]}) == '{"result":["a","b"]}'
    assert _leaned({"result": 3}) == '{"result":3}'


def test_a_result_that_says_nothing_keeps_its_shape():
    for result in (_mcp(""), _mcp(" \n"), {"content": [], "isError": False}, {"result": ""}, {}):
        assert json.loads(_leaned(result)) == result


def test_content_that_is_not_adks_writing_of_a_result_is_never_touched():
    for content in (
        "plain text",
        "",
        PRETTY,  # JSON, but not as ADK writes a result: a tool's own text
        '{"a":1}',
        '{"a": 1}  ',
        '{"a": 1, "a": 2}',
        "{'python': 'repr'}",
        '["a", "list"]',
        '{"cut": "off',
        "[1, 2]",
    ):
        assert lean_text(content) is content


def test_non_ascii_text_and_deep_values_come_out_as_they_went_in():
    text = "Zürich — 東京 — 🙂 —   — \\n is two characters here"
    assert _leaned(_mcp(text)) == text
    assert _leaned({"result": text}) == text
    deep: Any = "bottom"
    for _ in range(50):
        deep = {"in": [deep]}
    assert json.loads(_leaned({"deep": deep})) == {"deep": deep}


# --- one request -----------------------------------------------------------------------


def _request(*results: tuple[str, Any]) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = [{"role": "system", "content": '{"content": [], "isError": false}'}]
    for call_id, result in results:
        messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": call_id}]})
        messages.append({"role": "tool", "tool_call_id": call_id, "content": _as_adk_writes(result)})
    return messages


def test_only_tool_results_change_and_the_given_messages_never_do():
    messages = _request(("c1", _mcp("first")), ("c2", {"ok": True}))
    before = json.dumps(messages)
    sent = lean_tool_messages(messages)
    assert json.dumps(messages) == before and sent is not messages
    assert [m["content"] for m in sent if m["role"] == "tool"] == ["first", '{"ok":true}']
    # The other roles go as they are, whatever their text looks like: the same objects.
    assert [a is b for a, b in zip(sent, messages)] == [True, True, False, True, False]
    assert sent[2] == {"role": "tool", "tool_call_id": "c1", "content": "first"}


def test_the_role_some_models_name_differently_is_a_tool_result_too():
    (sent,) = lean_tool_messages([{"role": "tool_responses", "tool_call_id": "c1", "content": _as_adk_writes(_mcp("hi"))}])
    assert sent["content"] == "hi"


def test_nothing_to_lean_gives_the_same_list_back():
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "tool", "tool_call_id": "c1", "content": "already text"},
        {"role": "tool", "tool_call_id": "c2", "content": [{"type": "text", "text": '{"a": 1}'}]},
        "not a message",
    ]
    assert lean_tool_messages(messages) is messages


def test_a_result_leans_the_same_way_every_time_it_is_sent():
    # Each call builds its messages again, as ADK does for every model call: a result that
    # came out differently would break the provider's cached prefix behind it.
    first = lean_tool_messages(_request(("c1", _mcp(PRETTY, structuredContent=ROWS)), ("c2", {"n": 1})))
    again = lean_tool_messages(_request(("c1", _mcp(PRETTY, structuredContent=ROWS)), ("c2", {"n": 1}), ("c3", _mcp("new"))))
    assert [m["content"] for m in again][: len(first)] == [m["content"] for m in first]
    # Found again, not worked out again: the very text it gave the first time.
    assert again[2]["content"] is first[2]["content"]


# --- once per text ---------------------------------------------------------------------


def test_a_text_is_read_once_and_found_again_as_a_new_object():
    reads: list[str] = []

    def read(text: str) -> str:
        reads.append(text)
        return text.upper()

    once = OncePerText(read, max_chars=1_000)
    assert once("k", "".join(["ab", "c"])) == "ABC" and once("k", "".join(["a", "bc"])) == "ABC"
    assert reads == ["abc"]
    # The same key and length with another text is read, never mistaken for the first.
    assert once("k", "xyz") == "XYZ" and once("k", "abc") == "ABC"
    assert reads == ["abc", "xyz", "abc"] and len(once) == 1
    # Another key is another entry.
    assert once("other", "abc") == "ABC" and len(once) == 2


def test_what_is_held_is_bounded_and_the_longest_unused_goes_first():
    reads: list[str] = []

    def read(text: str) -> str:
        reads.append(text)
        return text

    once = OncePerText(read, max_chars=250)
    for key in ("a", "b"):
        once(key, key * 100)
    once("a", "a" * 100)  # used again: now the newer of the two
    once("c", "c" * 100)  # over the bound: "b" goes
    assert len(once) == 2
    once("a", "a" * 100)
    once("b", "b" * 100)
    assert [text[0] for text in reads] == ["a", "b", "c", "b"]
    # One text longer than the bound is still held while it is the latest.
    assert once("big", "x" * 1_000) == "x" * 1_000 and len(once) == 1


# --- the client ------------------------------------------------------------------------


def _settings(lean: bool) -> ClientSettings:
    return ClientSettings(
        retry=retry_policy.Settings(retries=0, first_wait=0.0, max_wait=0.0),
        retry_budget_seconds=0.0,
        overflow_kept_steps=2,
        lean_tool_results=lean,
    )


def _answer() -> Any:
    return litellm.ModelResponse(
        choices=[{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
        usage={"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    )


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Each request the client makes, with ``outcomes`` answered in turn and then a plain
    answer. Stands in for ADK's own client, the one place every request passes last: the
    names ADK binds to LiteLLM on first use are left alone, so no later test finds them
    unbound."""
    requests: list[dict[str, Any]] = []

    async def provider(self: Any, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        requests.append({"model": model, "messages": messages, "tools": tools, **kwargs})
        outcome = OUTCOMES.pop(0) if OUTCOMES else _answer()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    OUTCOMES.clear()
    monkeypatch.setattr(lite_llm.LiteLLMClient, "acompletion", provider)
    return requests


# What the stand-in provider answers next, each once: an error to raise, or a response.
OUTCOMES: list[Any] = []


def test_the_client_sends_results_as_they_are_unless_a_product_turns_leaning_on(sent: list[dict[str, Any]]):
    assert ClientSettings(retry=_settings(False).retry, retry_budget_seconds=0, overflow_kept_steps=2).lean_tool_results is False
    messages = _request(("c1", _mcp(PRETTY, structuredContent=ROWS)))
    asyncio.run(KeyedLiteLLMClient(lambda: _settings(False)).acompletion("m", messages, None))
    assert sent[-1]["messages"] is messages
    asyncio.run(KeyedLiteLLMClient(lambda: _settings(True)).acompletion("m", messages, None))
    assert [m["content"] for m in sent[-1]["messages"] if m["role"] == "tool"] == [PRETTY]
    # The caller's messages are its own: a retry or another client still reads them whole.
    assert messages[2]["content"] == _as_adk_writes(_mcp(PRETTY, structuredContent=ROWS))


def test_a_request_too_long_is_leaned_once_then_masked(sent: list[dict[str, Any]]):
    long_text = json.dumps({"rows": list(range(400))})
    messages = _request(*[(f"c{i}", _mcp(long_text)) for i in range(4)])
    OUTCOMES[:] = [litellm.ContextWindowExceededError(message="too long", model="m", llm_provider="openai"), "answer"]
    assert asyncio.run(KeyedLiteLLMClient(lambda: _settings(True)).acompletion("m", messages, None)) == "answer"
    first, second = ([m["content"] for m in request["messages"] if m["role"] == "tool"] for request in sent)
    # The tool's JSON text went as the tool wrote it, and stayed so on the second request:
    # leaning what was already leaned would have taken it for a result object.
    assert first == [long_text] * 4
    assert second[2:] == [long_text] * 2
    assert all(text != long_text and text.startswith(long_text[:200]) for text in second[:2])


# --- through ADK's own adapter ---------------------------------------------------------


def test_adks_adapter_writes_a_result_the_way_leaning_knows(sent: list[dict[str, Any]]):
    """The lean pass rewrites only ADK's own writing of a result. If an ADK upgrade writes
    it another way, results would go out as ADK writes them, unleaned and unnoticed: this
    fails instead."""
    envelope = _mcp(PRETTY, structuredContent=ROWS)
    request = LlmRequest(
        contents=[
            types.Content(role="user", parts=[types.Part(text="list them")]),
            types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="call_1", name="list_rows", args={}))]),
            types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(id="call_1", name="list_rows", response=envelope))]),
            types.Content(role="model", parts=[types.Part(function_call=types.FunctionCall(id="call_2", name="save", args={}))]),
            types.Content(role="user", parts=[types.Part(function_response=types.FunctionResponse(id="call_2", name="save", response={"result": "Saved."}))]),
        ]
    )

    def tool_messages(lean: bool) -> list[Any]:
        model = LiteLlm(model="openai/m", llm_client=KeyedLiteLLMClient(lambda: _settings(lean)))

        async def go() -> None:
            async for _ in model.generate_content_async(request):
                pass

        asyncio.run(go())
        return [m["content"] for m in sent[-1]["messages"] if m.get("role") == "tool"]

    assert tool_messages(lean=False) == [_as_adk_writes(envelope), _as_adk_writes({"result": "Saved."})]
    assert tool_messages(lean=True) == [PRETTY, "Saved."]
