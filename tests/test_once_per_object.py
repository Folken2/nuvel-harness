"""A reading kept beside its object: made once, made again when the object changes, gone
with the object. And what the harness reads of a tool result that way."""

from __future__ import annotations

import gc
import hashlib
import json
from typing import Any

import pytest
from google.adk.events import Event
from google.genai import types

from harness import result_text
from harness.once_per_object import OncePerObject, shallow
from harness.runs.loop_guard import repeats, step_for, steps_of


class Holder:
    def __init__(self, payload: Any) -> None:
        self.payload = payload


def _counting() -> tuple[OncePerObject[Holder, int], list[Any]]:
    reads: list[Any] = []

    def read(holder: Holder) -> int:
        reads.append(holder.payload)
        return len(reads)

    return OncePerObject(read, lambda holder: shallow(holder.payload)), reads


def test_an_object_is_read_once_and_each_object_for_itself():
    once, reads = _counting()
    one, other = Holder({"a": 1}), Holder({"a": 1})
    assert [once(one), once(one), once(other), once(one), once(other)] == [1, 1, 2, 1, 2]
    assert len(reads) == 2 and len(once) == 2


def test_an_object_that_changed_is_read_again():
    once, reads = _counting()
    holder = Holder({"a": "x", "b": [1]})
    once(holder)
    holder.payload["a"] = "y"  # a value replaced
    assert once(holder) == 2
    holder.payload["c"] = None  # a key added
    assert once(holder) == 3
    del holder.payload["c"]  # a key taken out
    assert once(holder) == 4
    holder.payload = dict(holder.payload)  # the payload itself replaced
    assert once(holder) == 5 and once(holder) == 5
    # A change deeper inside is what ``shallow`` can't see: this is for objects nobody
    # edits in place.
    holder.payload["b"].append(2)
    assert once(holder) == 5 and len(reads) == 5


def test_a_reading_goes_with_its_object_and_is_never_given_to_another():
    once, reads = _counting()
    for number in range(50):
        # A new object each time, often at the address the last one had.
        assert once(Holder({"n": number})) == number + 1
        gc.collect()
        assert len(once) == 0
    kept = [Holder(n) for n in range(10)]
    assert [once(holder) for holder in kept] == list(range(51, 61)) and len(once) == 10
    del kept[:5]
    gc.collect()
    assert len(once) == 5


def test_shallow_is_the_identity_of_a_value_and_of_a_dicts_values():
    inner = [1, 2]
    value = {"a": inner, "b": "text"}
    assert shallow(value) == shallow(value) and len(shallow(value)) == 3
    assert shallow(value) != shallow(dict(value))
    assert shallow(inner) == (id(inner),) and shallow(None) == (id(None),)


# --- a tool result -----------------------------------------------------------------------


def _result(response: Any, call_id: str | None = "call_1", name: str | None = "read_page") -> types.FunctionResponse:
    return types.FunctionResponse(id=call_id, name=name, response=response)


@pytest.fixture
def texts(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Each result written out as text, in order: the cost a reading saves."""
    written: list[Any] = []
    real = result_text.text_of

    def counting(response: Any) -> str:
        written.append(response)
        return real(response)

    monkeypatch.setattr(result_text, "text_of", counting)
    return written


def test_a_result_reads_as_its_text_with_keys_in_order():
    response = {"b": [1, {"z": "é ü", "a": None}], "a": "x" * 500}
    text = json.dumps(response, default=str, ensure_ascii=False, sort_keys=True)
    read = result_text.read(_result(response))
    assert (read.chars, read.start) == (len(text), text[:200])
    # The digests other pieces keep (a mark in a session, the name of a saved copy) are
    # those of the text, and of the call's id, the tool's name and the text.
    assert read.digest == hashlib.sha256(text.encode()).hexdigest()
    assert read.call_digest == hashlib.sha256(f"call_1\x00read_page\x00{text}".encode()).hexdigest()
    same_other_order = result_text.read(_result({"a": "x" * 500, "b": [1, {"a": None, "z": "é ü"}]}))
    assert same_other_order == read


def test_a_result_with_no_id_no_name_or_nothing_back_still_reads():
    bare = result_text.read(_result(None, call_id=None, name=None))
    assert (bare.chars, bare.start) == (4, "null")
    assert bare.call_digest == hashlib.sha256(b"\x00\x00null").hexdigest()
    # What isn't JSON is read as text, as it always was.
    assert result_text.read(_result({"made": object()})).start.startswith('{"made": "<object object at')


def test_a_result_is_written_out_once_however_often_it_is_looked_at(texts: list[Any]):
    result = _result({"page": 1, "text": "lorem " * 2_000})
    first = result_text.read(result)
    assert all(result_text.read(result) is first for _ in range(20))
    assert len(texts) == 1
    # The same content in another object is another result: read for itself.
    assert result_text.read(_result({"page": 1, "text": "lorem " * 2_000})) == first and len(texts) == 2


def test_a_result_that_became_another_is_read_again(texts: list[Any]):
    result = _result({"page": 1})
    before = result_text.read(result)
    result.response = {"page": 2}
    changed = result_text.read(result)
    result.id = "call_2"
    renumbered = result_text.read(result)
    result.name = "other_tool"
    renamed = result_text.read(result)
    assert len(texts) == 4
    assert before.digest != changed.digest == renumbered.digest == renamed.digest
    assert len({before.call_digest, changed.call_digest, renumbered.call_digest, renamed.call_digest}) == 4


def test_what_was_read_goes_when_the_result_does():
    before = len(result_text.read)
    results = [_result({"n": number}) for number in range(30)]
    for result in results:
        result_text.read(result)
    assert len(result_text.read) == before + 30
    del results, result
    gc.collect()
    assert len(result_text.read) == before


# --- the loop guard, which looks at every call and result of a run at every step --------


def _round(index: int, result: dict) -> list[Event]:
    call = types.Part(function_call=types.FunctionCall(id=f"c{index}", name="poll", args={"job": 1}))
    answer = types.Part(function_response=types.FunctionResponse(id=f"c{index}", name="poll", response=result))
    return [
        Event(invocation_id="run", author="agent", content=types.Content(role="model", parts=[call])),
        Event(invocation_id="run", author="agent", content=types.Content(role="user", parts=[answer])),
    ]


def test_a_step_reads_only_what_the_run_did_since_the_last_one(texts: list[Any]):
    events: list[Event] = []
    for index in range(40):
        events += _round(index, {"status": "busy", "log": "x" * 500})
        steps = steps_of(events, "run")
        assert repeats(steps, len(steps) - 1) == index + 1
    # Forty steps over a history that grew to forty results: forty readings, not 820.
    assert len(texts) == 40


def test_a_calls_digest_is_the_same_read_once_or_each_time():
    call = types.FunctionCall(id="c1", name="poll", args={"job": 1, "deep": {"b": 2, "a": [1]}})
    twin = types.FunctionCall(id="c2", name="poll", args={"deep": {"a": [1], "b": 2}, "job": 1})
    assert step_for(call).call == step_for(call).call == step_for(twin).call
    assert step_for(call).call != step_for(types.FunctionCall(id="c3", name="poll", args={"job": 2})).call
    # Arguments given again are a call read again.
    call.args = {"job": 2}
    assert step_for(call).call == step_for(types.FunctionCall(id="c3", name="poll", args={"job": 2})).call
