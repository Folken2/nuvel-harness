"""The citation marker an answer writes: ``[n]`` after the claim, several as ``[1][3]``.

A marker is read in prose only: not inside code (fenced or inline), and not as a link's
text (``[n](...)``) or a reference definition at a line's start (``[n]: ...``).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass

_FENCE_OPEN = re.compile(r" {0,3}(`{3,}|~{3,})")
_TICKS = re.compile(r"`+")
_MARKER = re.compile(r"(?<![\\!\w])\[(\d{1,4})\](?!\()")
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
    Each run is looked up once, so the scan stays linear in the runs."""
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
    """The numbers the text cites, in order, repeats included."""
    prose = _without_code_spans(_without_fences(text))
    prose = _DEFINITION.sub(lambda match: " " * len(match.group(0)), prose)
    return [int(match.group(1)) for match in _MARKER.finditer(prose)]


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
