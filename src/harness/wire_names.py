"""Every name of a service's that something outside a module reads: the keys on an
event's metadata, the keys of the frames a run sends, and the mark on a call the service
makes to itself, and the state key that marks a background task's session.

They all sit under one namespace, which is the product's: it calls ``use_namespace`` once,
before anything reads a name (wire_namespace.py). A client reads most of them, so a value
is a contract: change the namespace and every stored event and every client changes with it.

A name is read when it is used (``wire_names.PAUSED``), never copied at import, so a
module here can be imported before the product has said its namespace.
"""

from __future__ import annotations

from typing import Optional

# The names a client reads too. Each resolves through ``__getattr__`` when it is read, so
# ``from harness.wire_names import PAUSED`` works once the namespace is said.
__all__ = [
    "ANSWER_RESTARTED",
    "BAD_REPLY",
    "CITATIONS",
    "COST_USD",
    "INTERRUPTED",
    "MESSAGE_ID",
    "PAUSED",
    "REGENERATE",
    "RESPONSE_ID",
    "ROUTED_MODEL",
    "RUN_FRAME",
    "SOURCES",
    "STEER_FRAME",
    "STEER_ID",
    "TASK_FRAME",
    "TASK_MARK",
    "USAGE_FRAME",
    "use_namespace",
    "WEB_SEARCHES",
]

_namespace: Optional[str] = None

_METADATA = "metadata"
_FRAME = "frame"
_SCOPE = "scope"
_STATE = "state"

_NAMES: dict[str, tuple[str, str]] = {
    # On a model call's event. A client reads the first two; the ledger reads the others.
    "COST_USD": (_METADATA, "cost_usd"),
    "ROUTED_MODEL": (_METADATA, "routed_model"),
    "RESPONSE_ID": (_METADATA, "response_id"),
    "WEB_SEARCHES": (_METADATA, "web_searches"),
    "CACHE_WRITE_TOKENS": (_METADATA, "cache_write_tokens"),
    # On the first event of a reply asked for again after it broke off part-way: the
    # partial events since the last whole one are void (routing/ask_again.py).
    "ANSWER_RESTARTED": (_METADATA, "answer_restarted"),
    # On a reply that came whole and couldn't be used: what was wrong with it, by the kinds in
    # replies/. The ledger keeps it with the call (plugins/bad_replies.py).
    "BAD_REPLY": (_METADATA, "bad_reply"),
    # On the event after a connected app was skipped (plugins/unavailable.py).
    "UNAVAILABLE_TOOLS": (_METADATA, "unavailable_tools"),
    # On the event a run paused at its ceiling ends with (runs/ceiling.py).
    "PAUSED": (_METADATA, "paused"),
    # On the answer written for a call a restart interrupted (runs/resume.py).
    "INTERRUPTED": (_METADATA, "interrupted"),
    # On the person's message: its row's id, and that it repeats one (runs/regenerate.py).
    "MESSAGE_ID": (_METADATA, "message_id"),
    "REGENERATE": (_METADATA, "regenerate"),
    # On a tool call's event: the page its server attached, kept per call id
    # (tools/mcp_apps/, plugins/mcp_app_pages.py).
    "PAGES": (_METADATA, "pages"),
    # On a tool call's event: the sources its result carries, kept per call id; on an
    # answer's event: the numbers it cited and the ones it made up (sources/,
    # plugins/sources.py). In the session's state: every source's key, in number order,
    # under a name with a colon, which ADK's state schema check leaves to its owner.
    "SOURCES": (_METADATA, "sources"),
    "CITATIONS": (_METADATA, "citations"),
    "SOURCE_KEYS": (_STATE, "source_keys"),
    # On a message that joined a running turn: the client's id for it (runs/steering.py).
    "STEER_ID": (_METADATA, "steer_id"),
    # On a user-role message the agent wrote into the history itself, such as the
    # conversation's file list (files/file_list.py): not the person's words.
    "OWN_MESSAGE": (_METADATA, "own_message"),
    # On a message a run put into its own turn, such as a task's report (runs/steering.py):
    # shown where it went in, but not the person's words; and the tools whose answers it
    # was built from, which the approval gate weighs as outside content.
    "FROM_RUN": (_METADATA, "from_run"),
    "READ_FROM": (_METADATA, "read_from"),
    # In a confirmation's payload when the person answered something else (approval/).
    "NOT_DECIDED": (_METADATA, "not_decided"),
    # Frames: how a run ended, a message it took, a background task's progress, and that
    # a call's usage is in the ledger.
    "RUN_FRAME": (_FRAME, "run"),
    "STEER_FRAME": (_FRAME, "steer"),
    "TASK_FRAME": (_FRAME, "task"),
    "USAGE_FRAME": (_FRAME, "usage"),
    # On the ASGI scope of a call the service makes to itself (auth/middleware.py).
    "INTERNAL_CALL": (_SCOPE, "internal_call"),
    # A key of the session's state, set only on a background task's own session
    # (runs/tasks.py) and saved with it, so a resume knows the session is a task.
    "TASK_MARK": (_METADATA, "task"),
}


def use_namespace(namespace: str) -> None:
    """Say the namespace, once. Saying another one is refused: names already read, and
    events already stored, were spelled with the first."""
    global _namespace
    if not namespace:
        raise ValueError("a namespace can't be empty")
    if _namespace is not None and _namespace != namespace:
        raise RuntimeError(f"the wire namespace is already {_namespace!r}")
    _namespace = namespace


def namespace() -> str:
    if _namespace is None:
        raise RuntimeError("no wire namespace: the product calls wire_names.use_namespace first")
    return _namespace


def metadata_key(name: str) -> str:
    """A key on an event's ``custom_metadata``: namespace, underscore, name."""
    return f"{namespace()}_{name}"


def frame_key(name: str) -> str:
    """The one key of a frame a run sends beside ADK's events: namespace, then Name."""
    return f"{namespace()}{name[:1].upper()}{name[1:]}"


def state_key(name: str) -> str:
    """A key of the session's state: namespace, colon, name."""
    return f"{namespace()}:{name}"


def scope_key(name: str) -> str:
    """A key on an ASGI scope: namespace, dot, name."""
    return f"{namespace()}.{name}"


_SPELL = {_METADATA: metadata_key, _FRAME: frame_key, _SCOPE: scope_key, _STATE: state_key}


def all_names() -> dict[str, str]:
    """Each name and its value under the namespace."""
    return {name: _SPELL[kind](short) for name, (kind, short) in _NAMES.items()}


def __getattr__(name: str) -> str:
    if name == "NAMESPACE":
        return namespace()
    if name in _NAMES:
        kind, short = _NAMES[name]
        return _SPELL[kind](short)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
