"""A reading of an object, worked out the first time the object is seen.

A run's history only grows, and several pieces read all of it at every step: each tool
result and each call, again and again, for a text or a digest that comes out the same
every time. This keeps a reading beside the object it was read from, for as long as that
object lives, so a step pays only for what is new.

Kept by the object's identity, through a weak reference: an entry goes when its object
does, so nothing is ever forgotten by hand and nothing is held past its use. An object
that is new at every look (a copy made per request) is read each time, as it was before.

A reading stands only while the object is unchanged. ``shape`` says what to compare,
cheaply, at every look: whatever the reading depends on that can be seen without reading
the object again. A change that ``shape`` can't see is not noticed, so this is for
objects nobody edits in place: a session's events, which ADK shares with every request
and asks to be left as they are.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Hashable
from typing import Any, Generic, TypeVar

T = TypeVar("T")
V = TypeVar("V")


def shallow(value: Any) -> tuple[int, ...]:
    """A value's identity and, for a dict, that of each of its top-level values: a key
    set, replaced or taken out changes it; a change deeper inside does not."""
    if isinstance(value, dict):
        return (id(value), *map(id, value.values()))
    return (id(value),)


class _Ref(weakref.ref[Any]):
    """A weak reference that knows the key it is kept under, for when its object goes."""

    __slots__ = ("key",)
    key: int


class OncePerObject(Generic[T, V]):
    def __init__(self, read: Callable[[T], V], shape: Callable[[T], Hashable]) -> None:
        self._read = read
        self._shape = shape
        self._seen: dict[int, tuple[_Ref, Hashable, V]] = {}

    def __call__(self, thing: T) -> V:
        key = id(thing)
        shape = self._shape(thing)
        seen = self._seen.get(key)
        # The reference is checked too: an id is used again once its object is gone.
        if seen is not None and seen[0]() is thing and seen[1] == shape:
            return seen[2]
        found = self._read(thing)
        ref = _Ref(thing, self._gone)
        ref.key = key
        self._seen[key] = (ref, shape, found)
        return found

    def __len__(self) -> int:
        return len(self._seen)

    def _gone(self, ref: _Ref) -> None:
        seen = self._seen.get(ref.key)
        if seen is not None and seen[0] is ref:
            self._seen.pop(ref.key, None)
