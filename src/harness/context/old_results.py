"""Older tool results a request goes without, before anything is summarized.

Tool results are most of a long run's prompt, and the old ones are rarely read again. So
once a prompt nears the size at which history would be rolled up, the older results are
sent as a short preview with a note, with no model call. Often that is enough and no
summary is written at all.

Whether a prompt is near that size is asked of the request about to go, not of the last
one sent: a step that brings back one very large result would otherwise send it once with
everything older still whole, and that one call is the largest of the run. What the last
call was sent is known from the provider's own count; what has been added since (the
model's reply, the new results) is counted here, at four characters a token.

Three rules keep it cheap and safe:

- the newest results stay whole: every result of the step the model is on, then older
  ones while they fit in the protected share;
- results are masked in batches, only when one batch saves enough. A masked result
  changes the prompt from there on, so the provider's cached prefix is lost once per
  batch, never at every call;
- the same results are masked the same way at every later call, from a mark kept in the
  session: the key of the last masked result. A request masks everything up to it.

Pure, on the request's contents: the session keeps every result whole, and so does the
file the plugin saves (``plugins/old_results.py``), which the note names.

A result is found by its key at every later call, so its text is read once per result and
kept beside it (``result_text.py``), not once per call: a ``Result`` holds the text's
length and start, and reads the whole again only when asked (to save it). Until the
prompt nears the size, only the results new since the last call are looked at, for their
length.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from typing import Any, Optional

from google.genai import types

from .. import result_text
from ..once_per_object import OncePerObject

# The session state key the mark is kept under. Saved with the session, unlike the
# agent's other state (run_state.py), so the next turn masks the same results.
MARK_KEY = "agent_masked_until"
# What a masked result keeps of its start, so the model still sees what it was.
PREVIEW_CHARS = result_text.START_CHARS
# A result under this isn't worth a note of about the same size.
MIN_MASKED_CHARS = 1_000


@dataclass(frozen=True)
class MaskSettings:
    """Shares of the size at which the run's history is rolled up: results are masked
    once the prompt reaches ``trigger`` of it, the newest ``protect`` of it in results
    stays whole, and a batch must save ``min_saving`` of it."""

    trigger: float
    protect: float
    min_saving: float


@dataclass(frozen=True)
class Result:
    """One tool result in a request: where it is, and what masking it would save."""

    content: int
    part: int
    key: str
    name: str
    # Of its text: how long it is, and its first ``PREVIEW_CHARS`` characters.
    chars: int
    preview: str
    # In the step the model is on: never masked.
    newest_step: bool
    maskable: bool
    # What the tool returned, which ``text`` is read from.
    response: Any = field(repr=False, compare=False)

    @property
    def text(self) -> str:
        """The whole result as text. Read again at each use: what is kept is its length
        and its start, and only a result being saved needs the rest."""
        return result_text.text_of(self.response)

    @property
    def tokens(self) -> int:
        return tokens_of(self.chars)

    @property
    def saving(self) -> int:
        """Roughly what masking it saves, in tokens."""
        return max(self.tokens - tokens_of(PREVIEW_CHARS + 400), 0) if self.maskable else 0


def tokens_of(chars: int) -> int:
    """A size in tokens, by the usual rule of four characters each."""
    return chars // 4


# How much of a result's digest its key is. The key is the mark a session keeps and part
# of the name a saved copy is read by, so it reads the same at every later call.
_KEY_CHARS = 24


def _added_chars(content: types.Content) -> int:
    """Roughly the characters one message adds to a prompt."""
    chars = 0
    for part in content.parts or []:
        if part.text:
            chars += len(part.text)
        elif part.function_call is not None:
            chars += len(part.function_call.name or "") + len(json.dumps(part.function_call.args or {}, default=str))
        elif part.function_response is not None:
            chars += result_text.read(part.function_response).chars
    return chars


def coming_tokens(contents: list[types.Content], last_prompt_tokens: Optional[int]) -> Optional[int]:
    """Roughly what the request about to go counts: what the run's last model call was
    sent, as the provider counted it, and what the request has gained since, which is that
    call's reply and everything after it. None with no call yet: nothing is known then.

    Only those last messages are read, each result of them once (``result_text.py``).
    """
    if last_prompt_tokens is None:
        return None
    added = 0
    for content in reversed(contents):
        added += _added_chars(content)
        if content.role == "model":
            break
    return last_prompt_tokens + tokens_of(added)


def due(prompt_tokens: Optional[int], threshold: int, settings: MaskSettings) -> bool:
    """Whether a prompt of this size has reached the one at which older results are
    masked. ``prompt_tokens`` is what the request about to go counts (``coming_tokens``);
    with none known yet, it hasn't."""
    return prompt_tokens is not None and prompt_tokens >= settings.trigger * threshold


def results_of(contents: list[types.Content], never: Collection[str] = ()) -> list[Result]:
    """Every tool result of a request, oldest first. ``never`` names tools whose results
    always stay whole (instructions the model works from, say)."""
    found: list[tuple[int, int, types.FunctionResponse]] = []
    last_model = -1
    for index, content in enumerate(contents):
        if content.role == "model":
            last_model = index
        for position, part in enumerate(content.parts or []):
            if part.function_response is not None:
                found.append((index, position, part.function_response))
    results = []
    for index, position, response in found:
        name = response.name or ""
        read = result_text.read(response)
        results.append(
            Result(
                content=index,
                part=position,
                key=read.call_digest[:_KEY_CHARS],
                name=name,
                chars=read.chars,
                preview=read.start[:PREVIEW_CHARS],
                newest_step=index > last_model,
                maskable=name not in never and read.chars >= MIN_MASKED_CHARS,
                response=response.response,
            )
        )
    return results


def marked(results: list[Result], mark: Optional[str]) -> int:
    """How many of the results the mark covers, from the oldest: up to its first match.
    None when it matches nothing, as after the results it named were rolled up."""
    if mark is None:
        return 0
    return next((index + 1 for index, result in enumerate(results) if result.key == mark), 0)


def next_mark(
    results: list[Result],
    mark: Optional[str],
    prompt_tokens: Optional[int],
    threshold: int,
    settings: MaskSettings,
) -> Optional[str]:
    """The new mark when a further batch should be masked now; None to leave it.

    ``prompt_tokens`` is what the request about to go counts (``coming_tokens``); with
    none known yet, nothing is masked.
    """
    if not due(prompt_tokens, threshold, settings):
        return None
    start = marked(results, mark)
    # The newest results stay whole: the step the model is on, then what fits the share.
    protected = len(results)
    kept = 0
    for index in range(len(results) - 1, start - 1, -1):
        result = results[index]
        if not result.newest_step and kept + result.tokens > settings.protect * threshold:
            break
        kept += result.tokens
        protected = index
    batch = [result for result in results[start:protected] if result.maskable]
    if not batch or sum(result.saving for result in batch) < settings.min_saving * threshold:
        return None
    return batch[-1].key


def to_mask(results: list[Result], mark: Optional[str], after: Optional[str] = None) -> list[Result]:
    """The results a request with this mark goes without; with ``after``, only those past
    that earlier mark, which is the batch the mark's move added."""
    return [result for result in results[marked(results, after) : marked(results, mark)] if result.maskable]


# The preview each masked result goes out as, made once per result: every later call then
# sends the same object, so what reads the request after this (a digest, a size) reads a
# preview once too, and its note is written once. Kept under the ``note`` it was made
# with, one at a time: the same callable (a method, not a new lambda at each call) gets
# the kept preview back.
_previews: OncePerObject[types.FunctionResponse, dict[Any, types.FunctionResponse]] = OncePerObject(
    lambda response: {}, result_text.shape
)


def _preview(
    response: types.FunctionResponse, result: Result, note: Callable[[Result], str]
) -> types.FunctionResponse:
    made = _previews(response)
    try:
        preview = made.get(note)
    except TypeError:  # a note that can't be a key: nothing is kept for it
        made, preview = {}, None
    if preview is None:
        preview = response.model_copy(update={"response": {"preview": result.preview, "note": note(result)}})
        made.clear()
        made[note] = preview
    return preview


def masked(
    contents: list[types.Content], results: list[Result], note: Callable[[Result], str]
) -> list[types.Content]:
    """The contents with each of ``results`` as its preview and its note. Contents and
    parts that change are new objects: a request shares its parts with the session.
    ``note`` says the same for the same result every time it is asked."""
    by_content: dict[int, dict[int, Result]] = {}
    for result in results:
        by_content.setdefault(result.content, {})[result.part] = result
    sent = list(contents)
    for index, changes in by_content.items():
        parts = list(contents[index].parts or [])
        for position, result in changes.items():
            response = parts[position].function_response
            assert response is not None
            parts[position] = parts[position].model_copy(
                update={"function_response": _preview(response, result, note)}
            )
        sent[index] = contents[index].model_copy(update={"parts": parts})
    return sent
