"""Function tools whose parameters are described in their schema.

ADK builds a function tool's schema from its signature with pydantic, and sends the whole
docstring as the tool's description. A docstring's ``Args:`` block so reaches the model as
prose, while each property carries only a type and a generated ``title``. A model reads a
parameter's ``description`` where it fills the parameter in, so this moves each ``Args:``
entry there, once, for every tool built with these classes.

Also, on the way, two things pydantic writes that a model never needs:
- ``title`` on every schema (``"Task Id"``, ``"check_taskParams"``);
- an optional parameter as ``anyOf`` the type or null with a null default: leaving it out
  means the same, so it is declared as its type alone.

A ``description`` written in the signature (``Annotated[int, Field(description=...)]``)
stands; the ``Args:`` entry for it is dropped. Limits and fixed sets go in the signature
too (``Literal``, ``Field(ge=..., le=...)``), and pydantic puts them in the schema.

A tool is declared at every model call, and its declaration comes out the same each time.
So the described one is kept with the tool, keyed on what ADK's own declaration depends
on: ADK is asked again only when the function, its docstring, its options or ADK's method
changes. Each call gets a fresh copy (built directly from the JSON schema tree instead of
``copy.deepcopy``), so a caller can still prefix its name or add a field safely.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any, Optional

from google.adk.features import FeatureName, is_feature_enabled
from google.adk.tools import FunctionTool, LongRunningFunctionTool
from google.genai import types

_ARGS = re.compile(r"^(?P<indent>[ \t]*)Args:[ \t]*$", re.MULTILINE)
_ENTRY = re.compile(r"^(?P<name>\w+)(?:[ \t]*\([^)]*\))?:[ \t]*(?P<text>.*)$")


def split_args(doc: str) -> tuple[str, dict[str, str]]:
    """The description without its ``Args:`` block, and each entry's text by name.

    An entry is ``name: text`` at the block's first indent, its text running on over the
    lines indented deeper. The block ends at a line indented no deeper than ``Args:``
    (such as the note ADK appends to a long-running tool's description).
    """
    found = _ARGS.search(doc)
    if found is None:
        return doc, {}
    base = len(found.group("indent"))
    lines = doc[found.end() :].split("\n")[1:]
    entries: dict[str, list[str]] = {}
    current: Optional[list[str]] = None
    entry_indent: Optional[int] = None
    used = 0
    for line in lines:
        stripped = line.strip()
        indent = len(line) - len(line.lstrip())
        if not stripped:
            used += 1
            continue
        if indent <= base:
            break
        if entry_indent is None:
            entry_indent = indent
        entry = _ENTRY.match(stripped) if indent == entry_indent else None
        if entry is not None:
            current = entries.setdefault(entry.group("name"), [])
            current.append(entry.group("text"))
        elif current is not None and indent > entry_indent:
            current.append(stripped)
        else:
            break
        used += 1
    rest = "\n".join(lines[used:]).strip("\n")
    before = doc[: found.start()].rstrip()
    description = f"{before}\n\n{rest}" if rest else before
    return description, {name: " ".join(part for part in parts if part) for name, parts in entries.items()}


def clean_schema(schema: Any) -> Any:
    """The schema without JSON Schema boilerplate (``$schema``, string ``title``) and with
    pydantic's optional ``anyOf``/null wrapper collapsed to the underlying type."""
    if isinstance(schema, list):
        return [clean_schema(item) for item in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key in ("title", "$schema") and isinstance(value, str):
            continue
        if key in ("properties", "$defs") and isinstance(value, dict):
            out[key] = {name: clean_schema(sub) for name, sub in value.items()}
        else:
            out[key] = clean_schema(value)
    variants = out.get("anyOf")
    if isinstance(variants, list) and "default" in out and out["default"] is None:
        kept = [v for v in variants if not (isinstance(v, dict) and v.get("type") == "null")]
        if len(kept) == 1 and len(kept) < len(variants) and isinstance(kept[0], dict):
            rest = {k: v for k, v in out.items() if k not in ("anyOf", "default")}
            out = {**kept[0], **rest}
    return out


def _copy_json(value: Any) -> Any:
    """Fast deep copy for JSON-shaped schema trees (dicts, lists, primitives)."""
    if isinstance(value, dict):
        return {k: _copy_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_copy_json(item) for item in value]
    return value


def clone_declaration(declaration: types.FunctionDeclaration) -> types.FunctionDeclaration:
    """A caller-owned copy of a declaration, without ``copy.deepcopy`` on JSON schemas."""
    if declaration.parameters is not None or declaration.response is not None:
        return declaration.model_copy(deep=True)
    update: dict[str, Any] = {}
    if declaration.parameters_json_schema is not None:
        update["parameters_json_schema"] = _copy_json(declaration.parameters_json_schema)
    if declaration.response_json_schema is not None:
        update["response_json_schema"] = _copy_json(declaration.response_json_schema)
    return declaration.model_copy(update=update)


def describe(declaration: types.FunctionDeclaration) -> types.FunctionDeclaration:
    """The declaration with its ``Args:`` entries in its properties, in place."""
    description, entries = split_args(declaration.description or "")
    schema = declaration.parameters_json_schema
    if isinstance(schema, dict):
        schema = clean_schema(schema)
        for name, prop in (schema.get("properties") or {}).items():
            if name in entries and isinstance(prop, dict) and not prop.get("description"):
                prop["description"] = entries[name]
        declaration.parameters_json_schema = schema
    elif declaration.parameters is not None:
        for name, prop in (declaration.parameters.properties or {}).items():
            if name in entries and not prop.description:
                prop.description = entries[name]
    declaration.description = description or None
    return declaration


# (cache key, ADK's declaration, described declaration).
_Kept = tuple[tuple[Any, ...], types.FunctionDeclaration, types.FunctionDeclaration]


def _cached_declaration(
    tool: FunctionTool,
    kept: Optional[_Kept],
    super_get: Callable[[], Optional[types.FunctionDeclaration]],
    settings: tuple[Any, ...],
) -> tuple[Optional[_Kept], Optional[types.FunctionDeclaration]]:
    """``settings`` are the tool's own declaration settings, read by the tool itself."""
    if tool.func is None:
        return None, super_get()
    key = (
        # ADK's method that builds the declaration: a different one (patched, upgraded)
        # invalidates what was kept.
        getattr(super_get, "__func__", super_get),
        id(tool.func),
        getattr(tool.func, "__doc__", None),
        settings,
        is_feature_enabled(FeatureName.JSON_SCHEMA_FOR_FUNC_DECL),
    )
    if kept is not None and kept[0] == key:
        return kept, clone_declaration(kept[2])
    declaration = super_get()
    if declaration is None:
        return None, None
    if kept is not None and kept[1] == declaration:
        updated = (key, kept[1], kept[2])
        return updated, clone_declaration(kept[2])
    # ``describe`` writes into what it is given: the copy, so ADK's stays to compare with.
    updated = (key, declaration, describe(clone_declaration(declaration)))
    return updated, clone_declaration(updated[2])


class DescribedTool(FunctionTool):
    """A function tool with its parameters described in its schema."""

    _kept_declaration: Optional[_Kept] = None

    def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
        self._kept_declaration, declaration = _cached_declaration(
            self,
            self._kept_declaration,
            super()._get_declaration,
            (tuple(self._ignore_params), self._api_variant),
        )
        return declaration


class DescribedLongRunningTool(LongRunningFunctionTool):
    """The same for a tool whose answer comes later, such as the person's."""

    _kept_declaration: Optional[_Kept] = None

    def _get_declaration(self) -> Optional[types.FunctionDeclaration]:
        self._kept_declaration, declaration = _cached_declaration(
            self,
            self._kept_declaration,
            super()._get_declaration,
            (tuple(self._ignore_params), self._api_variant),
        )
        return declaration
