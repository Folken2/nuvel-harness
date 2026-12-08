"""What ``find_tools`` loads for a query. Pure.

Two forms:
- ``select:name_a,name_b``: those tools, by exact name.
- Keywords: the catalog ranked by them, best first, at most ``limit``. A word marked
  ``+word`` must appear in every match.

How keywords are ranked. A loaded tool is declared at every later model call, so a tool
loaded for nothing is paid for until the conversation ends, and one that is missed costs
another search. So:

- a name is read as its words (``create_event``, ``createEvent`` and ``CREATE_EVENT`` are
  all "create" and "event"), and a word counts most as one of those, then as part of a
  longer one ("calendar" in ``TEAMCALENDAR_CREATE_EVENT``), then in the description;
- a plural or a verb's "s" doesn't keep a word from matching ("events" finds
  ``create_event``, "create" finds "Creates an event"), though the word as written
  counts a little more;
- a word few tools have counts more than one most have: in "create calendar event",
  "calendar" says which tool is meant and "create" hardly does;
- words that say nothing about a tool ("the", "to", "for") are left out, and a short word
  matches only as a whole word, never inside another ("to" is not in "history");
- only matches near the best one are loaded: a tool that has one of three words is not
  loaded beside one that has all three.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache

SELECT = "select:"
REQUIRED = "+"

# What a word counts for, by where it was found.
_NAME_WORD = 6.0  # one of the name's words, as written
_NAME_WORD_STEM = 5.0  # one of them but for its ending
_IN_NAME = 4.0  # inside a longer word of the name
_DESCRIPTION_WORD = 2.0  # one of the description's words, ending aside
_IN_DESCRIPTION = 1.0  # inside a longer word of the description
# A word shorter than this matches only as a whole word.
_PART_MIN_CHARS = 3
# A match scoring under this share of the best one isn't loaded.
_NEAR_BEST = 0.4
# Words that tell tools apart no better than chance.
_FILLERS = frozenset(
    "a an and any are as at be by can do for from get how i in into is it me my of on or our "
    "please that the their this to up use using want with you your".split()
)

_NOT_A_WORD = re.compile(r"[^a-z0-9]+")
_CAPITAL_AFTER_SMALL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")


@dataclass(frozen=True)
class Selected:
    found: tuple[str, ...]
    # Names asked for that the catalog doesn't have.
    not_found: tuple[str, ...]


def is_select(query: str) -> bool:
    return query.strip().lower().startswith(SELECT)


def select(query: str, catalog: Mapping[str, str]) -> Selected:
    """The tools a ``select:`` query names, in the order asked, each once."""
    asked = [name.strip() for name in query.strip()[len(SELECT) :].split(",") if name.strip()]
    found: list[str] = []
    not_found: list[str] = []
    for name in dict.fromkeys(asked):
        (found if name in catalog else not_found).append(name)
    return Selected(tuple(found), tuple(not_found))


def _stem(word: str) -> str:
    """A word without its plural or its verb's "s": events, creates, entries, searches."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "shes", "ches", "xes", "zes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


@dataclass(frozen=True)
class _Text:
    """A name or a description as it is searched: lowercased, its words, and their stems."""

    lowered: str
    words: frozenset[str]
    stems: frozenset[str]


@lru_cache(maxsize=16384)
def _text(text: str) -> _Text:
    words = frozenset(word for word in _NOT_A_WORD.split(_CAPITAL_AFTER_SMALL.sub(" ", text).lower()) if word)
    return _Text(text.lower(), words, frozenset(_stem(word) for word in words))


def _found(word: str, name: _Text, description: _Text) -> float:
    """What one word of the query counts for in one tool; 0 when the tool doesn't have it."""
    stem = _stem(word)
    part = len(word) >= _PART_MIN_CHARS
    if word in name.words:
        return _NAME_WORD
    if stem in name.stems:
        return _NAME_WORD_STEM
    if part and (word in name.lowered or stem in name.lowered):
        return _IN_NAME
    if word in description.words or stem in description.stems:
        return _DESCRIPTION_WORD
    if part and (word in description.lowered or stem in description.lowered):
        return _IN_DESCRIPTION
    return 0.0


def rank(query: str, catalog: Mapping[str, str], limit: int) -> tuple[str, ...]:
    """The best matches for keywords: by score, then name, and only those near the best."""
    terms = [term.lower() for term in query.split() if term.strip(REQUIRED)]
    required = list(dict.fromkeys(term.lstrip(REQUIRED) for term in terms if term.startswith(REQUIRED)))
    asked = list(dict.fromkeys(word for term in terms for word in _NOT_A_WORD.split(term) if word))
    # A word the person marked as required always counts, filler or not.
    words = [word for word in asked if word not in _FILLERS or word in required] or asked
    if not words:
        return ()
    tools = [(name, _text(name), _text(description)) for name, description in catalog.items()]
    found = {word: [_found(word, name, description) for _, name, description in tools] for word in words}
    for word in required:
        if word not in found:
            found[word] = [_found(word, name, description) for _, name, description in tools]
    # A word in few tools says more about which one is meant than a word in most.
    weight = {
        word: math.log(1 + len(tools) / max(sum(1 for value in found[word] if value), 1)) for word in words
    }
    scored = []
    for index, (name, _, _) in enumerate(tools):
        if any(not found[word][index] for word in required):
            continue
        score = sum(found[word][index] * weight[word] for word in words)
        if score > 0:
            scored.append((-score, name))
    scored.sort()
    if not scored:
        return ()
    near = scored[0][0] * _NEAR_BEST
    return tuple(name for score, name in scored[:limit] if score <= near)
