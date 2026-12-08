"""Older tool results sent as previews: under which key, from when, and at what cost.

The rules first (context/old_results.py), then the plugin through a real ADK runner.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import Any, AsyncGenerator, ClassVar, Iterator

import pytest
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmRequest, LlmResponse
from google.adk.runners import InMemoryRunner
from google.adk.tools import FunctionTool
from google.genai import types

from harness import result_text
from harness.context.old_results import (
    MARK_KEY,
    MIN_MASKED_CHARS,
    PREVIEW_CHARS,
    MaskSettings,
    coming_tokens,
    due,
    marked,
    masked,
    next_mark,
    results_of,
    to_mask,
)
from harness.files import conversation_files
from harness.files.conversation_files import FilesRule
from harness.files.tool_result_copy import masked_copy_name
from harness.plugins.old_results import OldResultsPlugin

SETTINGS = MaskSettings(trigger=0.6, protect=0.2, min_saving=0.1)
THRESHOLD = 10_000


def _page(page: int) -> dict:
    return {"page": page, "text": f"page {page}: " + "lorem ipsum " * 700}


def _contents(pages: int) -> list[types.Content]:
    contents = [types.Content(role="user", parts=[types.Part(text="read on")])]
    for page in range(pages):
        call = types.FunctionCall(id=f"c{page}", name="read_page", args={"page": page})
        answer = types.FunctionResponse(id=f"c{page}", name="read_page", response=_page(page))
        contents.append(types.Content(role="model", parts=[types.Part(function_call=call)]))
        contents.append(types.Content(role="user", parts=[types.Part(function_response=answer)]))
    return contents


# --- the rules ---------------------------------------------------------------------------


def test_a_results_key_is_of_its_call_its_tool_and_its_text():
    (first, second) = results_of(_contents(2))
    text = json.dumps(_page(0), default=str, ensure_ascii=False, sort_keys=True)
    # A session keeps this key as its mark, and a saved copy is named by it: it has to
    # come out the same in every later run, on any version.
    assert first.key == hashlib.sha256(f"c0\x00read_page\x00{text}".encode()).hexdigest()[:24]
    assert (first.chars, first.preview, first.text) == (len(text), text[:PREVIEW_CHARS], text)
    assert (first.content, first.part, first.name, first.maskable) == (2, 0, "read_page", True)
    assert first.key != second.key
    # Only the results after the last model message are the step the model is on.
    assert (first.newest_step, second.newest_step) == (False, True)


def test_small_results_and_named_tools_always_stay_whole():
    contents = _contents(1)
    small = types.FunctionResponse(id="s1", name="read_page", response={"text": "x" * (MIN_MASKED_CHARS - 100)})
    contents.append(types.Content(role="user", parts=[types.Part(function_response=small)]))
    assert [result.maskable for result in results_of(contents)] == [True, False]
    assert [result.maskable for result in results_of(contents, never={"read_page"})] == [False, False]


def test_nothing_is_masked_until_the_prompt_reaches_the_trigger():
    assert not due(None, THRESHOLD, SETTINGS) and not due(5_999, THRESHOLD, SETTINGS)
    assert due(6_000, THRESHOLD, SETTINGS)
    results = results_of(_contents(6))
    assert next_mark(results, None, 5_999, THRESHOLD, SETTINGS) is None
    assert next_mark(results, None, None, THRESHOLD, SETTINGS) is None


def test_a_requests_size_is_the_last_calls_count_and_what_has_come_since():
    contents = _contents(3)
    # No call yet: nothing is known, and nothing is read to guess it.
    assert coming_tokens(contents, None) is None
    # The last call was sent everything up to the third page's call. Since then the
    # request has gained that call (the model's reply) and its result.
    call = len("read_page") + len(json.dumps({"page": 2}))
    page = len(json.dumps(_page(2), default=str, ensure_ascii=False, sort_keys=True))
    assert coming_tokens(contents, 4_300) == 4_300 + (call + page) // 4
    # Two results of one step both count, and so does a person's message after a reply.
    both = [*contents, types.Content(role="user", parts=list(contents[-1].parts))]
    assert coming_tokens(both, 4_300) == 4_300 + (call + 2 * page) // 4
    said = [types.Content(role="model", parts=[types.Part(text="x" * 400)]), types.Content(role="user", parts=[types.Part(text="y" * 800)])]
    assert coming_tokens(said, 1_000) == 1_300


def test_a_batch_ends_before_the_protected_newest_results_and_a_mark_covers_up_to_itself():
    results = results_of(_contents(6))
    mark = next_mark(results, None, 13_000, THRESHOLD, SETTINGS)
    # The last result is the step the model is on, and stays whole. Each older one is
    # larger than the protected share, so none of them is kept whole with it.
    assert mark == results[4].key and marked(results, mark) == 5
    assert [result.key for result in to_mask(results, mark)] == [result.key for result in results[:5]]
    # Nothing more is worth a batch until enough new results have come.
    assert next_mark(results, mark, 13_000, THRESHOLD, SETTINGS) is None
    more = results_of(_contents(9))
    moved = next_mark(more, mark, 13_000, THRESHOLD, SETTINGS)
    assert moved == more[7].key and [r.key for r in to_mask(more, moved, after=mark)] == [r.key for r in more[5:8]]
    # A mark that names nothing in the request (its results were rolled up) covers nothing.
    assert marked(results, "no such key") == 0 and to_mask(results, "no such key") == []


def test_a_masked_result_is_a_new_object_and_the_request_shares_nothing_changed():
    contents = _contents(3)
    results = results_of(contents)

    def note(result: Any) -> str:
        return f"[shortened: {result.chars} characters]"

    sent = masked(contents, results[:2], note)
    assert sent is not contents and len(sent) == len(contents)
    preview = sent[2].parts[0].function_response
    assert preview.response == {"preview": results[0].preview, "note": f"[shortened: {results[0].chars} characters]"}
    assert (preview.id, preview.name) == ("c0", "read_page")
    # The session's own result is untouched, and what wasn't masked is the same object.
    assert contents[2].parts[0].function_response.response == _page(0)
    assert sent[6] is contents[6] and sent[1] is contents[1]
    # Asked again, a result goes out as the very preview it went out as before: whatever
    # reads the request after this reads each preview once, and its note is written once.
    again = masked(contents, results[:2], note)
    assert again[2].parts[0].function_response is preview
    # Under another note it is another preview.
    other = masked(contents, results[:2], lambda result: "[gone]")
    assert other[2].parts[0].function_response.response["note"] == "[gone]"


# --- the plugin, through ADK -------------------------------------------------------------

READS: list[int] = []


def read_page(page: int) -> dict:
    """Reads one long page."""
    READS.append(page)
    return _page(page)


class Reader(BaseLlm):
    """Reads ``pages`` pages, one a step, and keeps what each request held."""

    model: str = "reader"
    pages: ClassVar[int] = 0
    # Each request's tool results, the objects themselves.
    sent: ClassVar[list[list[types.FunctionResponse]]] = []

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        Reader.sent.append(
            [part.function_response for content in llm_request.contents for part in content.parts or [] if part.function_response]
        )
        if len(READS) < Reader.pages:
            part = types.Part(function_call=types.FunctionCall(id=f"c{len(READS)}", name="read_page", args={"page": len(READS)}))
        else:
            part = types.Part(text="done")
        size = sum(len(str(content)) for content in llm_request.contents) // 4
        yield LlmResponse(
            content=types.Content(role="model", parts=[part]),
            usage_metadata=types.GenerateContentResponseUsageMetadata(prompt_token_count=size, candidates_token_count=1),
        )


@pytest.fixture
def texts(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Each result written out as text, in order: what reading a result costs."""
    written: list[Any] = []
    real = result_text.text_of

    def counting(response: Any) -> str:
        written.append(response)
        return real(response)

    monkeypatch.setattr(result_text, "text_of", counting)
    return written


@pytest.fixture
def keeps_files() -> Iterator[None]:
    conversation_files.set_rule(FilesRule(enabled=lambda: True, in_conversation=lambda state: True))
    yield
    conversation_files.set_rule(FilesRule(enabled=lambda: False, in_conversation=lambda state: False))


def _read(pages: int) -> tuple[InMemoryRunner, Any]:
    READS.clear()
    Reader.sent = []
    Reader.pages = pages
    runner = InMemoryRunner(
        app=App(
            name="probe",
            root_agent=LlmAgent(name="probe", model=Reader(), tools=[FunctionTool(read_page)]),
            plugins=[OldResultsPlugin(SETTINGS, reader="read_document", fallback_threshold=THRESHOLD)],
        )
    )

    async def go() -> Any:
        session = await runner.session_service.create_session(app_name="probe", user_id="u")
        async for _ in runner.run_async(
            user_id="u", session_id=session.id, new_message=types.Content(role="user", parts=[types.Part(text="read on")])
        ):
            pass
        return await runner.session_service.get_session(app_name="probe", user_id="u", session_id=session.id)

    return runner, asyncio.run(go())


def _is_preview(response: types.FunctionResponse) -> bool:
    return set(response.response or {}) == {"preview", "note"}


def test_under_the_trigger_only_a_new_result_is_read_and_only_once(texts: list[Any]):
    _, session = _read(2)
    assert len(Reader.sent) == 3 and not any(_is_preview(r) for request in Reader.sent for r in request)
    assert MARK_KEY not in session.state
    # Most model calls of most runs: the plugin read what had come since the last call, for
    # its length. Two results in three calls, each read once and never again.
    assert texts == [_page(0), _page(1)]


def test_a_request_that_would_pass_the_trigger_is_masked_before_it_goes():
    _read(3)
    # Four model calls. The last request holds three pages, which is past the trigger; the
    # one before it held two and was under. The two older pages go as previews in that last
    # request already: it is never sent whole for the call after it to find too large.
    assert [sum(_is_preview(r) for r in request) for request in Reader.sent] == [0, 0, 0, 2]


def test_past_the_trigger_older_results_go_as_previews_and_each_result_is_read_once(texts: list[Any]):
    _, session = _read(10)
    # Ten results in eleven model calls: each was written out as text once, not at every
    # call after it came.
    assert len(texts) == 10
    last = Reader.sent[-1]
    assert len(last) == 10 and [_is_preview(r) for r in last][:6] == [True] * 6 and not _is_preview(last[-1])
    preview = last[0].response
    whole = json.dumps(_page(0), default=str, ensure_ascii=False, sort_keys=True)
    assert preview["preview"] == whole[:PREVIEW_CHARS] and f"it was {len(whole):,} characters" in preview["note"]
    # No file was kept (no product said this conversation keeps any), and the note says so.
    assert "The rest wasn't kept" in preview["note"]
    # The mark is in the session, so the next turn masks the same results: it is the key
    # of the last result that went out as a preview.
    results = results_of(_contents(10))
    assert marked(results, session.state[MARK_KEY]) == sum(_is_preview(r) for r in last)
    # The session keeps every result whole.
    stored = [p.function_response for e in session.events for p in (e.content.parts if e.content else None) or [] if p.function_response]
    assert [r.response for r in stored] == [_page(page) for page in range(10)]


def test_a_masked_result_is_the_same_object_in_every_later_request():
    _read(10)
    first_masked = next(index for index, request in enumerate(Reader.sent) if request and _is_preview(request[0]))
    previews = [request[0] for request in Reader.sent[first_masked:]]
    assert len(previews) >= 3 and all(preview is previews[0] for preview in previews)
    # And a prompt's start stays the same from call to call once it is masked.
    assert len({json.dumps(preview.response) for preview in previews}) == 1


def test_where_files_are_kept_a_batch_is_saved_whole_under_the_name_its_note_gives(keeps_files: None):
    runner, session = _read(10)
    first = results_of(_contents(10))[0]
    name = masked_copy_name("read_page", first.key)
    assert repr(name) in Reader.sent[-1][0].response["note"]

    async def saved() -> tuple[list[str], Any]:
        where = dict(app_name="probe", user_id="u", session_id=session.id)
        keys = await runner.artifact_service.list_artifact_keys(**where)
        (key,) = [key for key in keys if key.endswith(name)]
        return keys, await runner.artifact_service.load_artifact(filename=key, **where)

    keys, part = asyncio.run(saved())
    assert part.text == first.text == json.dumps(_page(0), default=str, ensure_ascii=False, sort_keys=True)
    # One copy for each masked result, none for the ones still whole.
    assert len(keys) == sum(_is_preview(r) for r in Reader.sent[-1])


def test_a_mark_from_an_earlier_turn_masks_the_same_results_from_the_first_call(texts: list[Any]):
    contents = _contents(4)
    mark = results_of(contents)[1].key
    going = to_mask(results_of(contents), mark)
    assert [result.key for result in going] == [result.key for result in results_of(contents)[:2]]
    # With a mark in the session the results are read even under the trigger: they have to
    # be found to go out the way they went out before.
    assert len(texts) == 4
