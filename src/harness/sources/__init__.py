"""What the product may import from this package: the names in ``__all__``."""

from .extractors import Extractor, ToolCall, extract
from .instruction import CITE_INSTRUCTION
from .markers import MarkerCheck, check_markers, find_markers
from .numbers import number, saved_keys, source_key
from .record import Source, SourceDraft, parse_source
from .stamp import CITE_KEY, cite_entry, stamp_result

__all__ = [
    "CITE_INSTRUCTION",
    "CITE_KEY",
    "Extractor",
    "MarkerCheck",
    "Source",
    "SourceDraft",
    "ToolCall",
    "check_markers",
    "cite_entry",
    "extract",
    "find_markers",
    "number",
    "parse_source",
    "saved_keys",
    "source_key",
    "stamp_result",
]
