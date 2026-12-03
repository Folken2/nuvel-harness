"""JSON Patch (RFC 6902) over plain JSON values, with JSON Pointers (RFC 6901). Pure.

``apply_patch(document, operations)`` applies every operation in order to a copy of the
document, or none of them: the first operation that can't apply is the answer, by its
index, its ``op`` and its path, with a message a model can act on. The input is never
changed.

Values are what ``json.loads`` returns: dicts with string keys, lists, strings, numbers,
booleans and None. ``test`` compares them as JSON does, so ``true`` never equals ``1``,
while ``1`` equals ``1.0``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_OPS = ("add", "remove", "replace", "move", "copy", "test")
_NEEDS_VALUE = ("add", "replace", "test")
_NEEDS_FROM = ("move", "copy")


@dataclass(frozen=True)
class PatchApplied:
    document: object


@dataclass(frozen=True)
class PatchRefused:
    # Which operation, counted from 0, and what it said, as far as it said it.
    index: int
    op: str | None
    path: str | None
    message: str


class _Refusal(Exception):
    """Raised inside this module only; ``apply_patch`` turns it into a ``PatchRefused``."""


def apply_patch(document: object, operations: Sequence[object]) -> PatchApplied | PatchRefused:
    result = copy.deepcopy(document)
    for index, operation in enumerate(operations):
        op = path = None
        try:
            if not isinstance(operation, Mapping):
                raise _Refusal("an operation must be an object with op and path")
            raw_op, raw_path = operation.get("op"), operation.get("path")
            op = raw_op if isinstance(raw_op, str) else None
            path = raw_path if isinstance(raw_path, str) else None
            result = _apply_one(result, operation)
        except _Refusal as refusal:
            where = f" at {path!r}" if path is not None else ""
            name = f" ({op})" if op else ""
            return PatchRefused(
                index=index,
                op=op,
                path=path,
                message=f"JSON Patch operation {index + 1}{name}{where}: {refusal}. Nothing was changed.",
            )
    return PatchApplied(document=result)


def _apply_one(document: object, operation: Mapping[object, object]) -> object:
    op = operation.get("op")
    if not isinstance(op, str):
        raise _Refusal('it needs "op", a string')
    if op not in _OPS:
        raise _Refusal(f"{op!r} isn't a JSON Patch operation (use one of {', '.join(_OPS)})")
    path = operation.get("path")
    if not isinstance(path, str):
        raise _Refusal('it needs "path", a JSON Pointer string')
    tokens = _tokens(path)
    if op in _NEEDS_VALUE and "value" not in operation:
        raise _Refusal(f'{op} needs a "value"')
    if op in _NEEDS_FROM:
        source = operation.get("from")
        if not isinstance(source, str):
            raise _Refusal(f'{op} needs "from", a JSON Pointer string')
        from_tokens = _tokens(source)
        value = _get(document, from_tokens, source)
        if op == "move":
            if tokens[: len(from_tokens)] == from_tokens and len(tokens) > len(from_tokens):
                raise _Refusal("a value can't be moved into itself")
            if tokens == from_tokens:
                return document
            document = _remove(document, from_tokens, source)
        return _add(document, tokens, path, copy.deepcopy(value))
    if op == "add":
        return _add(document, tokens, path, copy.deepcopy(operation["value"]))
    if op == "remove":
        return _remove(document, tokens, path)
    if op == "replace":
        _get(document, tokens, path)
        if not tokens:
            return copy.deepcopy(operation["value"])
        return _add(_remove(document, tokens, path), tokens, path, copy.deepcopy(operation["value"]))
    if not _same(_get(document, tokens, path), operation["value"]):
        raise _Refusal("the value there isn't the one the test expects")
    return document


def _tokens(pointer: str) -> list[str]:
    if pointer == "":
        return []
    if not pointer.startswith("/"):
        raise _Refusal(f"a JSON Pointer must be empty or start with '/', not {pointer!r}")
    tokens = []
    for raw in pointer[1:].split("/"):
        rest = raw.replace("~0", "").replace("~1", "")
        if "~" in rest:
            raise _Refusal("'~' in a pointer must be an escape, ~0 for '~' or ~1 for '/'")
        tokens.append(raw.replace("~1", "/").replace("~0", "~"))
    return tokens


def _pointer(tokens: Sequence[str]) -> str:
    return "".join("/" + token.replace("~", "~0").replace("/", "~1") for token in tokens)


def _index(container: list[object], token: str, *, adding: bool) -> int:
    if token == "-":
        if not adding:
            raise _Refusal("'-' (the end of an array) works only with add")
        return len(container)
    if not token.isdigit() or (len(token) > 1 and token.startswith("0")) or not token.isascii():
        raise _Refusal(f"{token!r} is not an array index")
    index = int(token)
    if index > len(container) or (index == len(container) and not adding):
        raise _Refusal(f"index {index} is out of range for an array of {len(container)}")
    return index


def _parent(document: object, tokens: Sequence[str]) -> object:
    parent = document
    for depth, token in enumerate(tokens[:-1]):
        parent = _child(parent, token, _pointer(tokens[: depth + 1]))
    return parent


def _child(container: object, token: str, where: str) -> object:
    if isinstance(container, dict):
        if token not in container:
            raise _Refusal(f"{where} doesn't exist")
        return container[token]
    if isinstance(container, list):
        return container[_index(container, token, adding=False)]
    raise _Refusal(f"the parent of {where} is not an object or array")


def _get(document: object, tokens: Sequence[str], path: str) -> object:
    value = document
    for depth, token in enumerate(tokens):
        value = _child(value, token, _pointer(tokens[: depth + 1]) if depth + 1 < len(tokens) else path)
    return value


def _add(document: object, tokens: Sequence[str], path: str, value: object) -> object:
    if not tokens:
        return value
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        parent[tokens[-1]] = value
    elif isinstance(parent, list):
        parent.insert(_index(parent, tokens[-1], adding=True), value)
    else:
        raise _Refusal(f"the parent of {path} is not an object or array")
    return document


def _remove(document: object, tokens: Sequence[str], path: str) -> object:
    if not tokens:
        raise _Refusal("the whole document can't be removed; use replace")
    parent = _parent(document, tokens)
    if isinstance(parent, dict):
        if tokens[-1] not in parent:
            raise _Refusal(f"{path} doesn't exist")
        del parent[tokens[-1]]
    elif isinstance(parent, list):
        del parent[_index(parent, tokens[-1], adding=False)]
    else:
        raise _Refusal(f"the parent of {path} is not an object or array")
    return document


def _same(left: object, right: object) -> bool:
    """JSON equality: a boolean is never a number, and key order doesn't count."""
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return type(left) is type(right) and left == right
