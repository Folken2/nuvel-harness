"""A finished span as the row it is kept as. Pure.

Each model call carries the whole conversation again, so a span's text isn't in its row:
the row keeps a hash for each message, and the message is stored once for its conversation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Optional

from opentelemetry.sdk.trace import ReadableSpan

from .recorder import Ended
from .store import SpanRow
from .versions import Version, tool_versions

KINDS = {"invoke_agent": "agent", "generate_content": "model", "execute_tool": "tool"}
TOOLS = "gen_ai.tool.definitions"
# A list of messages, each kept apart.
MESSAGE_LISTS = ("gen_ai.input.messages", "gen_ai.output.messages")
WHOLE_TEXTS = (
    "gen_ai.system_instructions",
    TOOLS,
    "gen_ai.tool.call.arguments",
    "gen_ai.tool.call.result",
    # Where ADK's older schema puts the same.
    "gcp.vertex.agent.llm_request",
    "gcp.vertex.agent.llm_response",
    "gcp.vertex.agent.tool_call_args",
    "gcp.vertex.agent.tool_response",
    "gcp.vertex.agent.data",
)
# What a step with no text still says. Anything else could quote what someone wrote.
SAFE_NAMES = frozenset(
    {
        "error.type",
        "gcp.vertex.agent.event_id",
        "gcp.vertex.agent.invocation_id",
        "gcp.vertex.agent.session_id",
        "gen_ai.agent.name",
        "gen_ai.conversation.id",
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.response.finish_reasons",
        "gen_ai.response.model",
        "gen_ai.skill.name",
        "gen_ai.system",
        "gen_ai.tool.call.id",
        "gen_ai.tool.name",
        "gen_ai.tool.type",
        "session.id",
        "user.id",
    }
)
SAFE_PREFIXES = ("gen_ai.request.", "gen_ai.usage.", "harness.")
# ADK's span for "these calls ran together": the calls have their own.
MERGED = "(merged tools)"
EVENT_ID = "gcp.vertex.agent.event_id"
MAX_TEXT_CHARS = 400_000
MAX_ERROR_CHARS = 2_000


def _time(nanoseconds: Optional[int]) -> datetime:
    return datetime.fromtimestamp((nanoseconds or 0) / 1e9, tz=timezone.utc)


def _clean(text: str) -> str:
    # Postgres keeps no NUL.
    return text.replace("\x00", "")


def _cut(text: str) -> str:
    """A text past the limit, as JSON still: cut JSON would read as nothing at all."""
    if len(text) <= MAX_TEXT_CHARS:
        return text
    return json.dumps({"truncated": True, "chars": len(text), "text": text[:MAX_TEXT_CHARS]}, ensure_ascii=False)


def _cut_message(message: Any) -> str:
    text = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
    if len(text) <= MAX_TEXT_CHARS:
        return text
    role = message.get("role", "") if isinstance(message, Mapping) else ""
    part = {"type": "text", "content": f"{text[:MAX_TEXT_CHARS]}... [cut from {len(text)} characters]"}
    return json.dumps({"role": role, "parts": [part]}, ensure_ascii=False)


def _parsed(value: Any) -> Any:
    try:
        return json.loads(value) if isinstance(value, str) else None
    except ValueError:
        return None


def _error(span: ReadableSpan, attributes: Mapping[str, Any], text: bool) -> tuple[Optional[str], Optional[str]]:
    kind, message = attributes.get("error.type"), span.status.description
    for event in span.events:
        if event.name == "exception" and event.attributes:
            kind = kind or event.attributes.get("exception.type")
            message = str(event.attributes.get("exception.message") or message or "")
    # An error can quote what it failed on.
    return kind, _clean(message)[:MAX_ERROR_CHARS] if text and message else None


def row_of(ended: Ended, *, text: bool) -> Optional[SpanRow]:
    """None for a span that isn't kept. The run's versions fill in as its model calls are read."""
    span, run, owner = ended.span, ended.run, ended.run.owner
    attributes = dict(span.attributes or {})
    if span.context is None or attributes.get("gen_ai.tool.name") == MERGED:
        return None
    texts: dict[str, str] = {}
    names: dict[str, Any] = {}

    def keep(body: str) -> str:
        body = _clean(body)
        key = hashlib.sha256(body.encode("utf-8", "replace")).hexdigest()
        texts[key] = body
        return key

    versions: list[Version] = []
    tools = _parsed(attributes.get(TOOLS))
    if tools:
        versions = tool_versions(tools)
        run.use(versions)
    for name in (*MESSAGE_LISTS, *WHOLE_TEXTS):
        value = attributes.pop(name, None)
        if value is None or not text:
            continue
        messages = _parsed(value) if name in MESSAGE_LISTS else None
        names[name] = [keep(_cut_message(m)) for m in messages] if isinstance(messages, list) else keep(_cut(str(value)))

    if not text:
        attributes = {
            name: value
            for name, value in attributes.items()
            if name in SAFE_NAMES or name.startswith(SAFE_PREFIXES) or name in owner.attributes
        }

    is_run = span.context.span_id == run.span_id
    kind = "run" if is_run else KINDS.get(str(attributes.get("gen_ai.operation.name")), "other")
    if is_run:
        versions = list(run.versions.values())
    failed = span.status.status_code.name == "ERROR"
    error_type, error_message = _error(span, attributes, text) if failed else (None, None)
    cost = run.costs.get(str(attributes.get(EVENT_ID))) if kind == "model" else None
    return SpanRow(
        span={
            "trace_id": f"{span.context.trace_id:032x}",
            "span_id": f"{span.context.span_id:016x}",
            "parent_span_id": f"{span.parent.span_id:016x}" if span.parent and (run.nested or not is_run) else None,
            "app_name": owner.app_name,
            "user_id": owner.user_id,
            "conversation_id": owner.conversation_id,
            "run_id": owner.run_id,
            "kind": kind,
            "name": span.name[:500],
            "versions": {key: v.hash for key, v in run.versions.items()} if is_run else None,
            "model": attributes.get("gen_ai.request.model"),
            "tool_name": attributes.get("gen_ai.tool.name"),
            "tokens_in": attributes.get("gen_ai.usage.input_tokens"),
            "tokens_out": attributes.get("gen_ai.usage.output_tokens"),
            "tokens_cached": attributes.get("gen_ai.usage.cache_read.input_tokens"),
            "cost_usd": Decimal(str(cost)) if cost is not None else None,
            "status": "error" if failed else "ok",
            "error_type": error_type,
            "error_message": error_message,
            "attributes": json.loads(_clean(json.dumps(attributes, default=str))),
            "texts": names,
            "started_at": _time(span.start_time),
            "ended_at": _time(span.end_time),
        },
        texts=texts,
        versions=versions,
    )
