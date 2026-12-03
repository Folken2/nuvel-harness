"""Changing a saved file's content without writing it all again. Pure.

Three ways, each behind the same version guard:

- ``apply_edits``: exact text replacements. Each edit's ``old`` must appear exactly once in
  the text as the edits before it left it. All apply, or none.
- ``apply_json_patch``: a JSON Patch (./json_patch.py) on content that is JSON. The result
  is written back with the given indent.
- ``rewrite``: the whole content replaced, for changes too large to edit.

The guard: every write names the version it was based on (``based_on``), and the caller
passes the version the file is at now (``current``). If the file has moved on, the write is
refused with the current version, so the agent reads the file again instead of overwriting
a change it hasn't seen. A write that would change nothing is refused too, so a no-op is
never reported as done.

Every answer is a value, never an exception: ``EditApplied`` with the new content, which
the caller saves as the next version, or ``EditRefused`` with a reason and a message the
model can act on. ``answer()`` gives the dict a tool returns, so a reloaded conversation
shows the same result the model read. Storage is the caller's.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from .json_patch import PatchRefused, apply_patch

Reason = Literal[
    "stale_version",
    "no_edits",
    "empty_old",
    "no_match",
    "several_matches",
    "no_change",
    "not_json",
    "bad_patch",
]


@dataclass(frozen=True)
class Edit:
    old: str
    new: str


@dataclass(frozen=True)
class EditApplied:
    content: str
    # The version the change was made on: the caller saves ``content`` as the next one.
    based_on: int

    def answer(self, version: int) -> dict[str, object]:
        """What the tool returns once the caller has saved the content as ``version``."""
        return {"ok": True, "version": version}


@dataclass(frozen=True)
class EditRefused:
    reason: Reason
    message: str
    current_version: int
    # The edit or patch operation that failed, counted from 0, when one did.
    edit_index: int | None = None
    # For an exact edit: how many times its ``old`` text was found.
    matches: int | None = None
    # For a patch operation: its path.
    path: str | None = None

    def answer(self) -> dict[str, object]:
        result: dict[str, object] = {
            "ok": False,
            "error": self.reason,
            "message": self.message,
            "current_version": self.current_version,
        }
        if self.edit_index is not None:
            result["edit"] = self.edit_index
        if self.matches is not None:
            result["matches"] = self.matches
        if self.path is not None:
            result["path"] = self.path
        return result


def apply_edits(content: str, edits: Sequence[Edit], *, based_on: int, current: int) -> EditApplied | EditRefused:
    if stale := _stale(based_on, current):
        return stale
    if not edits:
        return EditRefused("no_edits", "No edits were given, so nothing was changed.", current)
    text = content
    for index, edit in enumerate(edits):
        label = f"Edit {index + 1}"
        if not edit.old:
            return EditRefused(
                "empty_old",
                f"{label} has no text to find. Give the exact text to replace. Nothing was changed.",
                current,
                edit_index=index,
            )
        if edit.old == edit.new:
            return EditRefused(
                "no_change",
                f"{label} replaces its text with the same text. Nothing was changed.",
                current,
                edit_index=index,
            )
        found = text.count(edit.old)
        if found == 0:
            return EditRefused(
                "no_match",
                f"{label}: its text wasn't found{' after the edits before it' if index else ''}. Read the file"
                " again and copy the text exactly. Nothing was changed.",
                current,
                edit_index=index,
                matches=0,
            )
        if found > 1:
            return EditRefused(
                "several_matches",
                f"{label}: its text appears in {found} places. Include more of the text around it so it"
                " matches once. Nothing was changed.",
                current,
                edit_index=index,
                matches=found,
            )
        text = text.replace(edit.old, edit.new, 1)
    if text == content:
        return EditRefused("no_change", "The edits leave the file as it was. Nothing was changed.", current)
    return EditApplied(content=text, based_on=based_on)


def apply_json_patch(
    content: str, operations: Sequence[object], *, based_on: int, current: int, indent: int = 2
) -> EditApplied | EditRefused:
    if stale := _stale(based_on, current):
        return stale
    try:
        document = json.loads(content)
    except ValueError:
        return EditRefused(
            "not_json", "This file isn't JSON, so a JSON Patch can't apply. Use exact edits.", current
        )
    result = apply_patch(document, operations)
    if isinstance(result, PatchRefused):
        return EditRefused("bad_patch", result.message, current, edit_index=result.index, path=result.path)
    text = json.dumps(result.document, indent=indent, ensure_ascii=False)
    if text == json.dumps(document, indent=indent, ensure_ascii=False):
        return EditRefused("no_change", "The patch leaves the file as it was. Nothing was changed.", current)
    return EditApplied(content=text, based_on=based_on)


def rewrite(content: str, new_content: str, *, based_on: int, current: int) -> EditApplied | EditRefused:
    if stale := _stale(based_on, current):
        return stale
    if new_content == content:
        return EditRefused("no_change", "The new content is the same as the file's. Nothing was changed.", current)
    return EditApplied(content=new_content, based_on=based_on)


def _stale(based_on: int, current: int) -> EditRefused | None:
    if based_on == current:
        return None
    return EditRefused(
        "stale_version",
        f"The file is at v{current}, and this change was made on v{based_on}. Read v{current} and"
        " make the change on it. Nothing was changed.",
        current,
    )
