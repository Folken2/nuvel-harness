"""The citation marker an answer writes: ``[n]`` after the claim, several as ``[1][3]``,
and ``[n p.12]`` for the page of a document it read the claim on.

A marker is read in prose only, wherever it stands (after a space, a word, a figure, or
in a language written without spaces): not inside code (fenced or inline), not as a
link's text (``[n](...)``), the label of a reference link (``[docs][1]``) or a reference
definition at a line's start (``[n]: ...``).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

_FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})")
_TICKS = re.compile(r"`+")
_MARKER = re.compile(r"(?<![\\!])\[(\d{1,4})(?: p\. ?(\d{1,5}))?\](?!\()")
_PARAGRAPH_BREAK = re.compile(r"(\n[ \t]*\n)")
_DEFINITION = re.compile(r"^ {0,3}\[\d{1,4}\]:", re.MULTILINE)


def _closes(line: str, fence: str) -> bool:
    stripped = line.lstrip(" ")
    if len(line) - len(stripped) > 3 or not stripped.startswith(fence):
        return False
    return stripped.rstrip().strip(fence[0]) == ""


def _without_fences(text: str) -> str:
    """Fenced blocks blanked line by line; one never closed runs to the end."""
    lines = text.split("\n")
    fence = ""
    for index, line in enumerate(lines):
        if fence:
            if _closes(line, fence):
                fence = ""
            lines[index] = " " * len(line)
            continue
        opening = _FENCE_OPEN.match(line)
        if opening:
            fence = opening.group(1)
            lines[index] = " " * len(line)
    return "\n".join(lines)


def _without_code_spans(text: str) -> str:
    """Code spans blanked: a run of backticks closes at the next run of the same length.
    A span never crosses a blank line. Each run is looked up once, so the scan stays
    linear in the runs."""
    pieces = _PARAGRAPH_BREAK.split(text)
    return "".join(piece if index % 2 else _paragraph_without_code_spans(piece) for index, piece in enumerate(pieces))


def _paragraph_without_code_spans(text: str) -> str:
    runs = [(match.start(), match.end()) for match in _TICKS.finditer(text)]
    by_length: dict[int, list[int]] = {}
    for position, (start, end) in enumerate(runs):
        by_length.setdefault(end - start, []).append(position)
    spans: list[tuple[int, int]] = []
    position = 0
    while position < len(runs):
        start, end = runs[position]
        same = by_length[end - start]
        after = bisect_right(same, position)
        if after == len(same):
            position += 1
            continue
        closing = same[after]
        spans.append((start, runs[closing][1]))
        position = closing + 1
    if not spans:
        return text
    pieces = []
    last = 0
    for start, end in spans:
        pieces.extend((text[last:start], " " * (end - start)))
        last = end
    pieces.append(text[last:])
    return "".join(pieces)


def find_markers(text: str) -> list[int]:
    """The numbers the text cites, in order, repeats included. A marker's page
    (``[2 p.14]``) is the client's to read: it doesn't change the number."""
    prose = _without_code_spans(_without_fences(text))
    prose = _DEFINITION.sub(lambda match: " " * len(match.group(0)), prose)
    numbers: list[int] = []
    last_end = -1
    for match in _MARKER.finditer(prose):
        follows_bracket = match.start() > 0 and prose[match.start() - 1] == "]"
        if follows_bracket and match.start() != last_end:
            continue
        numbers.append(int(match.group(1)))
        last_end = match.end()
    return numbers


@dataclass(frozen=True)
class MarkerCheck:
    """The numbers an answer cited that exist (``used``) and that don't (``invented``),
    each once, in the order first cited."""

    used: list[int]
    invented: list[int]


def check_markers(text: str, known: int) -> MarkerCheck:
    """Checks the text's markers against the conversation's ``known`` sources, 1 to known."""
    used: list[int] = []
    invented: list[int] = []
    for number in find_markers(text):
        bucket = used if 1 <= number <= known else invented
        if number not in bucket:
            bucket.append(number)
    return MarkerCheck(used=used, invented=invented)
