"""A trace as OpenTelemetry's own JSON (OTLP), one complete request on one line. Pure."""

from __future__ import annotations

import datetime
import json
from collections.abc import Mapping, Sequence
from typing import Any

from .rows import MESSAGE_LISTS

_INTERNAL = 1
_OK, _ERROR = 1, 2


def _value(value: Any) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"boolValue": value}
    if isinstance(value, int):
        return {"intValue": str(value)}
    if isinstance(value, float):
        return {"doubleValue": value}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_value(item) for item in value]}}
    return {"stringValue": value if isinstance(value, str) else json.dumps(value)}


def _attributes(row: Mapping[str, Any], texts: Mapping[str, str]) -> dict[str, Any]:
    """The step's attributes with its text back. A text that is gone is left out."""
    found = dict(row["attributes"])
    for name, hashes in row["texts"].items():
        bodies = [texts[h] for h in ([hashes] if isinstance(hashes, str) else hashes) if h in texts]
        if bodies:
            found[name] = f"[{','.join(bodies)}]" if name in MESSAGE_LISTS and isinstance(hashes, list) else bodies[0]
    if row["cost_usd"] is not None:
        found["gen_ai.usage.cost"] = float(row["cost_usd"])
    return found


_EPOCH = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)


def _nanoseconds(at: datetime.datetime) -> str:
    # Whole microseconds: a float second has too few digits.
    return str((at - _EPOCH) // datetime.timedelta(microseconds=1) * 1000)


def otlp_line(rows: Sequence[Mapping[str, Any]], texts: Mapping[str, str]) -> str:
    spans = [
        {
            "traceId": row["trace_id"],
            "spanId": row["span_id"],
            **({"parentSpanId": row["parent_span_id"]} if row["parent_span_id"] else {}),
            "name": row["name"],
            "kind": _INTERNAL,
            "startTimeUnixNano": _nanoseconds(row["started_at"]),
            "endTimeUnixNano": _nanoseconds(row["ended_at"]),
            "attributes": [{"key": k, "value": _value(v)} for k, v in _attributes(row, texts).items() if v is not None],
            "status": {
                "code": _ERROR if row["status"] == "error" else _OK,
                **({"message": row["error_message"]} if row["error_message"] else {}),
            },
        }
        for row in rows
    ]
    resource = {"attributes": [{"key": "service.name", "value": {"stringValue": rows[0]["app_name"]}}]}
    return json.dumps({"resourceSpans": [{"resource": resource, "scopeSpans": [{"scope": {"name": "agent"}, "spans": spans}]}]})
