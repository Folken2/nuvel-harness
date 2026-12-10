"""Sends kept traces to a tool that takes OpenTelemetry."""

from __future__ import annotations

import base64
import json
from collections.abc import Iterable, Mapping

import httpx
from google.protobuf import json_format
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

_IDS = ("traceId", "spanId", "parentSpanId")


def to_protobuf(line: str) -> bytes:
    """One line, an OTLP request in JSON. Its ids are hex, which protobuf's own JSON
    reads as base64."""
    request = json.loads(line)
    for resource in request["resourceSpans"]:
        for scope in resource["scopeSpans"]:
            for span in scope["spans"]:
                for name in _IDS:
                    if span.get(name):
                        span[name] = base64.b64encode(bytes.fromhex(span[name])).decode()
    return json_format.ParseDict(request, ExportTraceServiceRequest()).SerializeToString()


def send(lines: Iterable[str], url: str, headers: Mapping[str, str], client: httpx.Client) -> int:
    """Each line as protobuf, which every tool takes (some refuse OTLP's JSON). How many
    went; ``httpx.HTTPStatusError`` at the first one refused."""
    sent = 0
    for line in lines:
        response = client.post(
            url, content=to_protobuf(line), headers={**headers, "Content-Type": "application/x-protobuf"}
        )
        response.raise_for_status()
        sent += 1
    return sent
