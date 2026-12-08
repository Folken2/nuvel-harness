"""A text read once and found again by the text itself, not by its object.

``OncePerObject`` knows a value by the object that holds it. Some texts come back as a
new object every time: the messages of a request are written afresh for each model call,
and each carries every earlier one again. This finds what was read from such a text by a
key the caller has for it and its length, then checks it against the text, which costs
one comparison where reading it costs a parse.

It holds the texts it was given and what was read from them, up to a number of
characters; past that, the ones not asked for longest go, and are read again if they
come back. A key that names two different texts is safe and only slower: each is read
again when it follows the other.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Hashable


def _held(text: str, read: str) -> int:
    """The characters one entry holds: a text read as itself is held once."""
    return len(text) if read is text else len(text) + len(read)


class OncePerText:
    def __init__(self, read: Callable[[str], str], max_chars: int) -> None:
        """``read`` is what to work out from a text: a text of its own, or the text
        itself. ``max_chars`` bounds the characters held, given and read together."""
        self._read = read
        self._max_chars = max_chars
        self._chars = 0
        self._seen: OrderedDict[tuple[Hashable, int], tuple[str, str]] = OrderedDict()

    def __call__(self, key: Hashable, text: str) -> str:
        at = (key, len(text))
        seen = self._seen.get(at)
        if seen is not None and seen[0] == text:
            self._seen.move_to_end(at)
            return seen[1]
        read = self._read(text)
        if seen is not None:
            self._chars -= _held(*seen)
        self._seen[at] = (text, read)
        self._seen.move_to_end(at)
        self._chars += _held(text, read)
        while self._chars > self._max_chars and len(self._seen) > 1:
            _, oldest = self._seen.popitem(last=False)
            self._chars -= _held(*oldest)
        return read

    def __len__(self) -> int:
        return len(self._seen)
