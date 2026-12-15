"""What an extractor reads, and running the product's extractors over one call.

An extractor is the product's knowledge of one tool's result: it returns the sources the
result carries, or nothing (an empty list or None) when the call isn't its tool's. One
that fails is logged by the error's type and skipped; a source never costs the call.
A draft with a bad address raises where it is made, so an extractor that reads many
hits makes each draft in its own ``try`` (or checks the address first) to keep the rest.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional, Sequence

from .record import SourceDraft

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Mapping[str, Any]
    result: Any


Extractor = Callable[[ToolCall], Optional[Iterable[SourceDraft]]]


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
