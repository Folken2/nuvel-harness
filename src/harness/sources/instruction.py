"""The lines that teach a model the marker ``markers.py`` reads. A product puts them in its
instruction where its tools that find sources are described."""

from __future__ import annotations

from .stamp import CITE_KEY

CITE_INSTRUCTION = (
    f"Some tool results start with a `{CITE_KEY}` list, and a message with files you can cite "
    "ends with one, that gives each source a number n. "
    "When a sentence of your answer rests on one of those sources, end it with the number "
    "in square brackets, like [1], or [1][3] for several; for a document with pages, add the "
    "page you read it on, like [2 p.14]. Cite only numbers from those lists, "
    "and never put a marker in code or in a link."
)
