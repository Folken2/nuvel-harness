"""What an extractor reads, and running the product's extractors over one call.

An extractor is the product's knowledge of one tool's result: it returns the sources the
result carries, or nothing (an empty list or None) when the call isn't its tool's. One
that fails is logged by the error's type and skipped; a source never costs the call.
A draft with a bad address raises where it is made, so an extractor that reads many
hits makes each draft in its own ``try`` (or checks the address first) to keep the rest.

A message extractor does the same for the person's message: the files it brings that an
answer can cite, read from the message's parts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from google.genai import types

from .record import SourceDraft

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Mapping[str, Any]
    result: Any


Extractor = Callable[[ToolCall], Optional[Iterable[SourceDraft]]]
MessageExtractor = Callable[[types.Content], Optional[Iterable[SourceDraft]]]


def extract(extractors: Sequence[Extractor], call: ToolCall) -> list[SourceDraft]:
    found: list[SourceDraft] = []
    for extractor in extractors:
        try:
            drafts = list(extractor(call) or [])
        except Exception as error:  # noqa: BLE001 - a source never costs the call
            logger.warning("sources of %s skipped: %s", call.name, type(error).__name__)
            continue
        found.extend(draft for draft in drafts if isinstance(draft, SourceDraft))
    return found


def extract_message(extractors: Sequence[MessageExtractor], message: types.Content) -> list[SourceDraft]:
    found: list[SourceDraft] = []
    for extractor in extractors:
        try:
            drafts = list(extractor(message) or [])
        except Exception as error:  # noqa: BLE001 - a source never costs the turn
            logger.warning("sources of a message skipped: %s", type(error).__name__)
            continue
        found.extend(draft for draft in drafts if isinstance(draft, SourceDraft))
    return found
