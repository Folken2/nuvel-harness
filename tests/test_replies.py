"""Argument repair, the empty-reply and cut-reply checks."""

from google.adk.models import LlmResponse
from google.genai import types

from harness.replies.argument_repair import declared_schemas, repair_arguments
from harness.replies.cut_reply import (
    clear_limit_error,
    cut_calls,
    dropped_call,
    held_ids,
    refusal,
    text_before_dropped_call,
    writes_call,
)
from harness.replies.empty_reply import is_empty
from harness.replies import written_call

SCHEMA = {
    "type": "object",
    "properties": {
        "count": {"type": "integer"},
        "ratio": {"type": "number"},
        "flag": {"type": "boolean"},
        "filters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
        "ids": {"type": "array", "items": {"type": "integer"}},
        "label": {"type": "string"},
        "maybe": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "either": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "note": {"type": "string"},
    },
    "required": ["count"],
}


def test_what_the_schema_settles_is_repaired_and_each_change_is_named_never_its_value():
    args = {"count": "5", "ratio": "2.5", "flag": "true", "filters": '{"limit": "3"}', "ids": '["1", 2]'}
    repaired, repairs = repair_arguments(args, SCHEMA)
    assert repaired == {"count": 5, "ratio": 2.5, "flag": True, "filters": {"limit": 3}, "ids": [1, 2]}
    assert [str(r) for r in repairs] == [
        "count: text to integer",
        "ratio: text to number",
        "flag: text to boolean",
        "filters: JSON text to object",
        "filters.limit: text to integer",
        "ids: JSON text to array",
        "ids[0]: text to integer",
    ]
    assert all("5" not in r.change for r in repairs)
    assert repair_arguments({"count": 1, "flag": "True"}, SCHEMA)[0] == {"count": 1, "flag": True}
    assert repair_arguments({"count": 1, "flag": "False"}, SCHEMA)[0] == {"count": 1, "flag": False}


def test_anything_in_doubt_is_left_for_the_tool():
    args = {
        "count": "5.5",  # not an integer
        "label": "7",  # a string is allowed
        "either": "7",  # fits two types
        "unknown": "1",  # a field the schema doesn't name
        "note": None,  # a null may mean "clear this field"
        "flag": "yes",  # not true/false
        "ratio": "inf",
    }
    repaired, repairs = repair_arguments(args, SCHEMA)
    assert repaired is args and repairs == []


def test_an_optional_value_takes_its_one_non_null_branch():
    repaired, repairs = repair_arguments({"count": 1, "maybe": "4"}, SCHEMA)
    assert repaired == {"count": 1, "maybe": 4} and [str(r) for r in repairs] == ["maybe: text to integer"]


def test_an_empty_object_where_no_object_is_meant_is_left_out_only_when_optional():
    repaired, repairs = repair_arguments({"count": 1, "label": {}}, SCHEMA)
    assert repaired == {"count": 1}
    assert [str(r) for r in repairs] == ["label: empty optional value left out"]
    # Required, it stays for the tool to refuse.
    kept, none = repair_arguments({"count": {}}, SCHEMA)
    assert kept == {"count": {}} and none == []


def test_refs_resolve_and_a_deep_schema_stops():
    schema = {"type": "object", "properties": {"n": {"$ref": "#/$defs/N"}}, "$defs": {"N": {"type": "integer"}}}
    assert repair_arguments({"n": "2"}, schema)[0] == {"n": 2}
    deep: dict = {"type": "integer"}
    for _ in range(12):
        deep = {"type": "object", "properties": {"x": deep}}
    args: dict = {"x": "1"}
    for _ in range(11):
        args = {"x": args}
    repaired, repairs = repair_arguments(args, deep)
    assert repairs == [] and repaired is args


def test_declared_schemas_reads_both_ways_adk_declares_a_tool():
    tools = [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(name="a", parameters_json_schema={"type": "object"}),
                types.FunctionDeclaration(
                    name="b",
                    parameters=types.Schema(type=types.Type.OBJECT, properties={"n": types.Schema(type=types.Type.INTEGER)}),
                ),
                types.FunctionDeclaration(name=None, parameters_json_schema={"type": "object"}),
            ]
        )
    ]
    schemas = declared_schemas(tools)
    assert set(schemas) == {"a", "b"}
    assert schemas["a"] == {"type": "object"}
    assert schemas["b"]["properties"]["n"]["type"] == "integer"


def _reply(*parts: types.Part, finish: types.FinishReason | None = types.FinishReason.STOP, **kw) -> LlmResponse:
    return LlmResponse(content=types.Content(role="model", parts=list(parts)), finish_reason=finish, **kw)


def test_an_empty_reply_is_one_with_nothing_to_go_on_from():
    assert is_empty(_reply())
    assert is_empty(_reply(types.Part(text="  ")))
    assert is_empty(_reply(types.Part(text="thinking", thought=True)))
    assert not is_empty(_reply(types.Part(text="Hi")))
    assert not is_empty(_reply(types.Part(function_call=types.FunctionCall(name="t", args={}))))
    # Partial, an error, or cut for another reason: not this check's.
    assert not is_empty(_reply(partial=True))
    assert not is_empty(_reply(error_code="X"))
    assert not is_empty(_reply(finish=types.FinishReason.MAX_TOKENS))


CALL = types.Part(function_call=types.FunctionCall(name="save", args={"text": "half"}))
LIMIT = types.FinishReason.MAX_TOKENS


def test_a_reply_cut_while_writing_a_call_has_its_calls_held_and_refused():
    cut = _reply(types.Part(text="Saving"), CALL, finish=LIMIT)
    assert [c.name for c in cut_calls(cut)] == ["save"]
    assert cut_calls(_reply(CALL)) == []  # finished normally
    assert cut_calls(_reply(CALL, finish=LIMIT, partial=True)) == []
    calls = cut_calls(cut)
    ids = held_ids(calls)
    assert len(ids) == 1 and ids[0].startswith("call-") and calls[0].id == ids[0]
    assert "Not run" in refusal("save")["error"] and refusal("save")["status"] == "error"


def test_a_dropped_call_is_told_apart_from_a_text_answer_cut_at_the_limit():
    unstreamed = _reply(types.Part(text="Here is"), finish=LIMIT, error_message="x were not a valid JSON object")
    assert dropped_call(unstreamed, call_streamed=False)
    # The stream's two halves: text cut at the limit, then nothing.
    text_half = _reply(types.Part(text="Here is"), finish=LIMIT)
    empty_half = _reply(finish=LIMIT)
    assert text_before_dropped_call(text_half, call_streamed=True)
    assert dropped_call(empty_half, call_streamed=True)
    # A text answer cut at the limit, with no call ever written, is left as it is.
    assert not dropped_call(text_half, call_streamed=False)
    assert not text_before_dropped_call(text_half, call_streamed=False)
    assert writes_call(_reply(CALL, partial=True))
    assert not writes_call(_reply(types.Part(text="x"), partial=True))


def test_a_held_cut_reply_is_not_an_error_that_ends_the_turn():
    reply = _reply(CALL, finish=LIMIT, error_code=LIMIT, error_message="limit")
    clear_limit_error(reply)
    assert reply.error_code is None and reply.error_message is None
    other = _reply(error_code="SAFETY", error_message="no")
    clear_limit_error(other)
    assert other.error_code == "SAFETY"


def test_a_call_written_as_text_is_told_apart_from_an_answer_about_one():
    written = (
        "<｜tool▁calls▁begin｜>search<｜tool▁calls▁end｜>",
        'Looking.\n<tool_call>{"name": "search", "arguments": {}}</tool_call>',
        "<function=search><parameter=q>x</parameter></function>",
        '<function_calls><invoke name="search"></invoke></function_calls>',
        '[TOOL_CALLS] [{"name": "search"}]',
    )
    for text in written:
        reply = _reply(types.Part(text=text))
        assert written_call.take_out(reply), text
        assert "search" not in str(reply.content)
    answers = (
        "Use a <div> for it.",
        "The markup is <tool_call>, and it closes with </tool_call>. Models learn it in training.",
        "An example:\n```\n<tool_call>{}</tool_call>\n```",
        "The list is [1, 2, 3]",
    )
    for text in answers:
        reply = _reply(types.Part(text=text))
        assert not written_call.take_out(reply), text
        assert reply.content.parts[0].text == text
    # A real call beside the text runs: nothing to ask for.
    assert not written_call.take_out(_reply(types.Part(text=written[0]), types.Part(function_call=types.FunctionCall(name="search"))))
