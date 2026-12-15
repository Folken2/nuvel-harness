"""The citation marker an answer writes: ``[n]`` after the claim, several as ``[1][3]``.

A marker is read in prose only: not inside code (fenced or inline), and not as a link's
text (``[n](...)``) or a reference definition at a line's start (``[n]: ...``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[^\n]*$", re.MULTILINE | re.DOTALL)
_INLINE_CODE = re.compile(r"(`+)(?:(?!\1).)+?\1", re.DOTALL)
_MARKER = re.compile(r"(?<![\\!\w])\[(\d{1,4})\](?!\()")
_DEFINITION = re.compile(r"^ {0,3}\[\d{1,4}\]:", re.MULTILINE)


def _blank(match: re.Match[str]) -> str:
    return " " * len(match.group(0))


def find_markers(text: str) -> list[int]:
    """The numbers the text cites, in order, repeats included."""
    prose = _FENCE.sub(_blank, text)
    prose = _INLINE_CODE.sub(_blank, prose)
    prose = _DEFINITION.sub(_blank, prose)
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
