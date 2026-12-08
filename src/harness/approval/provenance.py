"""Whether a run has read anything from outside the conversation since the person last
wrote: an app's records, an email, a web page, a document, code output.

Read off the session's events, not kept in the run's state, so it holds across a pause
for an approval or a question, when a run's temporary state is dropped. A tool's answer
counts as outside unless its name is in ``inside``, the product's list of tools whose
answers carry nothing a third party wrote, or ``inside_answer`` says so of that one answer:
a tool whose answers are inside only sometimes, such as code that ran with no network and
no files given to it, which only the product can tell from the answer. Answers the person gives (to a question, to an
approval) are theirs, and so are their messages; the agent's own notes in their turn are
not their words, and don't end the search. Nor does a message the run put in itself, such
as a background task's report (runs/steering.py): it counts as outside when the task read
a tool outside ``inside``, since the report is made from what it read. A file the person attached is not their words
either: an uploaded PDF or a pasted document was written by someone else, so a message that
carries one counts as outside, whether the file is still inline or ADK's artifact plugin has
moved it out and left a reference.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Optional

from google.adk.events import Event
from google.genai import types

from ..runs.own_messages import is_own_message
from ..runs.steering import is_run_written, read_from


# What SaveFilesAsArtifactsPlugin leaves in a message in place of the file it moved out.
MOVED_FILE = "[Uploaded Artifact:"

# Whether one tool answer carries nothing a third party wrote, though its tool isn't inside.
InsideAnswer = Callable[[types.FunctionResponse], bool]


def _carries_file(event: Event) -> bool:
    if event.author != "user" or is_own_message(event) or event.content is None:
        return False
    return any(
        part.inline_data is not None or part.file_data is not None or (part.text or "").lstrip().startswith(MOVED_FILE)
        for part in event.content.parts or []
    )


def _person_wrote(event: Event) -> bool:
    if event.author != "user" or is_own_message(event) or is_run_written(event) or event.content is None:
        return False
    return any(part.text and part.text.strip() for part in event.content.parts or [])


def read_outside_since_person(
    events: Sequence[Event], inside: Iterable[str], *, inside_answer: Optional[InsideAnswer] = None
) -> bool:
    """Whether a tool outside ``inside`` has answered since the person's last message,
    other than with an answer ``inside_answer`` vouches for."""
    allowed = frozenset(inside)

    def outside(response: types.FunctionResponse) -> bool:
        if response.name in allowed:
            return False
        return inside_answer is None or not inside_answer(response)

    for event in reversed(events):
        if _carries_file(event):
            return True
        if any(name not in allowed for name in read_from(event)):
            return True
        if _person_wrote(event):
            return False
        if event.author == "user":
            continue
        if any(outside(response) for response in event.get_function_responses()):
            return True
    return False
