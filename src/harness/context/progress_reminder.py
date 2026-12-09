"""Where a reminder to say what's going on goes in a model request. Pure.

A model can make tool call after tool call without a word for the person. From their
side the run looks stuck, even while it makes progress. After ``after_steps`` such
steps in a row, one short message joins the request, right after the results of the
last of them, asking the model to tell the person what it has done and what comes next.

- **A step** is one model message with tool calls. It is silent when it has no text for
  the person: thinking doesn't count, and neither does a call, unless the tool is one of
  ``speaking_tools`` (a tool that asks the person something, say).
- **A stretch** ends where the model says something or a user-role message with text
  comes in (the person's, or one written into the history as theirs). Each stretch gets
  one reminder at most, however long it runs.
- **Placement.** The reminder is put back at the same place on every later call, worked
  out again from the request each time: the messages before it never change, so a
  provider's cached prefix stays good, and nothing has to be remembered between calls.
  The request is the only place it goes: the session, the transcript and a reload never
  see it.

The plugin is ``plugins/progress_reminder.py``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from google.genai import types

__all__ = ["ReminderSettings", "with_reminders"]

DEFAULT_TEXT = (
    "(A note from the system, not from the person.) You have made several tool calls in a "
    "row without a word to the person, so from their side it may look stuck. Before your "
    "next call, tell them in a sentence or two what you have done so far and what you are "
    "doing next, then go on."
)


@dataclass(frozen=True)
class ReminderSettings:
    """``after_steps`` silent steps in a row get one reminder with ``text``.
    ``speaking_tools`` name tools whose call counts as words for the person.
    ``in_tasks``: whether a background task's run, with nobody watching, gets it too."""

    after_steps: int = 5
    text: str = DEFAULT_TEXT
    speaking_tools: frozenset[str] = field(default_factory=frozenset)
    in_tasks: bool = False

    def __post_init__(self) -> None:
        if self.after_steps < 1:
            raise ValueError("after_steps must be at least 1")


def _has_words(content: types.Content) -> bool:
    parts = content.parts
    if not parts:
        return False
    return any(part.text and not part.thought for part in parts)


def _only_results(content: types.Content) -> bool:
    parts = content.parts
    return bool(parts) and all(part.function_response is not None for part in parts)


def _places(contents: Sequence[types.Content], settings: ReminderSettings) -> list[int]:
    """The indexes after which a reminder goes, one per silent stretch that reached
    ``after_steps`` with its last step's results back."""
    places: list[int] = []
    silent = 0
    reminded = False
    speaking_tools = settings.speaking_tools
    after_steps = settings.after_steps
    index = 0
    total = len(contents)
    while index < total:
        content = contents[index]
        if content.role == "model":
            has_call = False
            speaks = False
            for part in content.parts or ():
                if part.text and not part.thought:
                    speaks = True
                    break
                call = part.function_call
                if call is not None:
                    has_call = True
                    if (call.name or "") in speaking_tools:
                        speaks = True
                        break
            if speaks or not has_call:
                silent, reminded = 0, False
            else:
                silent += 1
                # The step's results: the user-role messages of results right after it.
                end = index
                while end + 1 < total and contents[end + 1].role == "user" and _only_results(contents[end + 1]):
                    end += 1
                if silent >= after_steps and not reminded and end > index:
                    places.append(end)
                    reminded = True
                index = end
        elif _has_words(content):
            silent, reminded = 0, False
        index += 1
    return places


def with_reminders(contents: Sequence[types.Content], settings: ReminderSettings) -> list[types.Content]:
    """The request's messages with each reminder in its place. ``contents`` is not changed."""
    places = _places(contents, settings)
    if not places:
        return list(contents)
    place_set = set(places)
    reminder = types.Content(role="user", parts=[types.Part(text=settings.text)])
    out: list[types.Content] = []
    for index, content in enumerate(contents):
        out.append(content)
        if index in place_set:
            out.append(reminder)
    return out
