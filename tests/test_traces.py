"""Traces: what a run leaves behind when its service keeps them, as a service does by
default. In Postgres with HARNESS_TEST_DB set to one (``postgresql+asyncpg://...``)."""

import asyncio
import datetime
import json
import os
import sys
import textwrap
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import create_async_engine

from harness.service import ServiceOptions, Stores, add_erasure_routes, create_service
from harness.traces import SpanRow, SqlTraceStore, TraceOptions, TraceOwner, Version, send, skill_versions
from harness.traces import tracing as tracing_module
from harness.traces.otlp import otlp_line
from harness.traces.sending import to_protobuf
from harness.traces.versions import tool_versions

SECRET = "the quarterly figures"
FORGOTTEN: list[tuple] = []
AGENT = '''
from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.models import BaseLlm, LlmResponse
from google.genai import types
from harness import wire_names


class Scripted(BaseLlm):
    async def generate_content_async(self, request, stream=False):
        answered = any(p.function_response for c in request.contents for p in c.parts)
        parts = [types.Part(text="done")] if answered else [
            types.Part(function_call=types.FunctionCall(id="c1", name="look", args={"q": "the quarterly figures"})),
            types.Part(function_call=types.FunctionCall(id="c2", name="load_skill", args={"skill_name": "decks"})),
            types.Part(function_call=types.FunctionCall(id="c3", name="refuse", args={})),
        ]
        if answered and stream:
            yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="do")]), partial=True)
        yield LlmResponse(
            content=types.Content(role="model", parts=parts), finish_reason="STOP",
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=10, candidates_token_count=3, cached_content_token_count=4),
            custom_metadata={wire_names.COST_USD: 0.5 if answered else 0.25},
        )


def look(q: str) -> dict:
    """Looks."""
    return {"found": q}


def load_skill(skill_name: str) -> dict:
    """Loads a skill."""
    return {"skill": skill_name}


def refuse() -> dict:
    """Fails."""
    return {"error": "no luck with the quarterly figures"}


app = App(name="NAME", root_agent=LlmAgent(
    name="helper", model=Scripted(model="fake"), instruction="be nice", tools=[look, load_skill, refuse]))
'''


class Kept:
    """A store that only remembers."""

    def __init__(self):
        self.rows, self.texts, self.versions, self.erased, self.fail = [], {}, [], [], None

    async def write(self, rows, texts):
        if self.fail:
            raise self.fail
        self.rows += [row.span for row in rows]
        self.texts.update(texts)

    async def write_versions(self, versions):
        self.versions += versions

    async def erase(self, app_name, user_id, conversation_id):
        self.erased.append((app_name, user_id, conversation_id))

    def of(self, kind):
        return [row for row in self.rows if row["kind"] == kind]


class NothingToErase:
    async def erase_conversation(self, *_):
        return self

    async def erase_user(self, *_):
        return self

    def as_dict(self):
        return {}


@pytest.fixture
def agents(tmp_path, monkeypatch):
    """A folder with one agent that says nothing of traces."""
    name = f"helper_{uuid.uuid4().hex[:8]}"
    (tmp_path / name).mkdir()
    (tmp_path / name / "__init__.py").write_text("from . import agent\n")
    (tmp_path / name / "agent.py").write_text(textwrap.dedent(AGENT).replace("NAME", name))
    monkeypatch.syspath_prepend(str(tmp_path))
    yield tmp_path, name
    tracing_module.use_tracing(None)
    for module in [m for m in sys.modules if m.split(".")[0] == name]:
        del sys.modules[module]


def run(agents, *, traces="default", streaming=True, erase=False, session="s1"):
    """One turn over HTTP, in a service that says nothing of traces unless told to."""
    folder, name = agents
    options = {} if traces == "default" else {"traces": traces}
    service = create_service(
        ServiceOptions(agents_dir=str(folder), **options),
        Stores(session_uri=None, connect_args=lambda uri: {}),
        tasks=lambda runs: None,
    )
    add_erasure_routes(service.app, service.runs, NothingToErase(), forget=[lambda *whose: FORGOTTEN.append(whose)])
    with TestClient(service.app) as client:
        assert client.post(f"/apps/{name}/users/u1/sessions/{session}").status_code == 200
        body = {"appName": name, "userId": "u1", "sessionId": session, "streaming": streaming,
                "newMessage": {"role": "user", "parts": [{"text": f"hi, {SECRET}"}]}}
        answer = client.post("/run_sse", json=body)
        assert answer.status_code == 200 and "done" in answer.text
        if erase:
            assert client.delete(f"/erasure/apps/{name}/users/u1/sessions/{session}").status_code == 200
    return service


def test_an_erasure_drops_what_the_product_holds_in_memory(agents):
    FORGOTTEN.clear()
    run(agents, erase=True)
    assert FORGOTTEN == [(agents[1], "u1", "s1")]


def recorded(agents, **options):
    store = Kept()
    run(agents, traces=TraceOptions(store=store, **options))
    return store


def test_an_agent_that_asks_for_nothing_has_its_steps_kept(agents, monkeypatch):
    store = Kept()
    # The session database a service would have.
    monkeypatch.setattr(Stores, "traces", lambda self: store)
    run(agents)
    assert {row["kind"] for row in store.rows} == {"run", "agent", "model", "tool"}
    assert SECRET in json.dumps(store.texts)


def test_a_service_can_keep_none(agents, monkeypatch):
    monkeypatch.setattr(Stores, "traces", lambda self: pytest.fail("asked for a store"))
    assert run(agents, traces=None).tracing is None


def test_with_sessions_in_memory_nothing_is_kept_and_runs_go_on(agents):
    service = run(agents)
    assert service.tracing is not None and service.tracing.writer is None
    assert service.tracing.recorder.take() == []




def test_text_is_put_on_spans_only_to_be_kept(agents):
    """A tool the spans are sent to gets none from a service that keeps none."""
    from opentelemetry import trace
    from opentelemetry.sdk.trace import SpanProcessor, TracerProvider

    class Sent(SpanProcessor):
        said = ""

        def on_end(self, span):
            self.said += json.dumps(dict(span.attributes), default=str)

    if not hasattr(trace.get_tracer_provider(), "add_span_processor"):
        trace.set_tracer_provider(TracerProvider())
    sent = Sent()
    trace.get_tracer_provider().add_span_processor(sent)
    run(agents)
    assert "generate_content" in sent.said and SECRET not in sent.said


def test_a_run_is_a_tree_of_its_steps(agents):
    store = recorded(agents)
    [root], [agent] = store.of("run"), store.of("agent")
    assert root["parent_span_id"] is None and agent["parent_span_id"] == root["span_id"]
    assert {row["parent_span_id"] for row in store.of("model") + store.of("tool")} == {agent["span_id"]}
    assert {(row["app_name"], row["user_id"], row["conversation_id"]) for row in store.rows} == {(agents[1], "u1", "s1")}
    assert len({row["run_id"] for row in store.rows}) == 1
    # What ADK says about calls that ran together isn't another call.
    assert sorted(row["tool_name"] for row in store.of("tool")) == ["load_skill", "look", "refuse"]
    assert all(row["ended_at"] >= row["started_at"] for row in store.rows)


@pytest.mark.parametrize("streaming", [True, False])
def test_each_model_call_has_its_tokens_and_its_own_cost(agents, streaming):
    store = Kept()
    run(agents, traces=TraceOptions(store=store), streaming=streaming)
    calls = sorted(store.of("model"), key=lambda row: row["started_at"])
    assert [(c["model"], c["tokens_in"], c["tokens_out"], c["tokens_cached"]) for c in calls] == [("fake", 10, 3, 4)] * 2
    assert [float(c["cost_usd"]) for c in calls] == [0.25, 0.5]


def test_a_tool_that_failed_says_so(agents):
    store = recorded(agents)
    status = {row["tool_name"]: (row["status"], row["error_type"]) for row in store.of("tool")}
    assert status["look"] == ("ok", None)
    assert status["refuse"] == ("error", "TOOL_ERROR")


def test_text_is_kept_once_and_found_again(agents):
    store = recorded(agents)
    calls = sorted(store.of("model"), key=lambda row: row["started_at"])
    first, second = (call["texts"]["gen_ai.input.messages"] for call in calls)
    # The second call resends the first's conversation, by the same hashes.
    assert second[: len(first)] == first
    assert json.loads(store.texts[first[0]]) == {"role": "user", "parts": [{"content": f"hi, {SECRET}", "type": "text"}]}
    [looked] = [row for row in store.of("tool") if row["tool_name"] == "look"]
    assert json.loads(store.texts[looked["texts"]["gen_ai.tool.call.result"]]) == {"found": SECRET}
    assert SECRET not in json.dumps([row["attributes"] for row in store.rows])


def test_without_text_none_is_kept(agents):
    store = recorded(agents, text=False)
    assert store.rows and store.texts == {}
    assert SECRET not in json.dumps(store.rows, default=str)


def test_without_text_the_older_schemas_is_dropped_too(agents, monkeypatch):
    from opentelemetry import trace

    from harness.plugins import TracePlugin

    started = TracePlugin.before_tool_callback

    async def older(self, **kwargs):
        # What ADK's first telemetry schema, and any field it may add, would say.
        for name in ("gcp.vertex.agent.tool_call_args", "some.new.field"):
            trace.get_current_span().set_attribute(name, SECRET)
        return await started(self, **kwargs)

    monkeypatch.setattr(TracePlugin, "before_tool_callback", older)
    store = recorded(agents, text=False)
    assert store.of("tool") and SECRET not in json.dumps(store.rows, default=str)
    assert all(row["attributes"]["gen_ai.tool.name"] for row in store.of("tool"))


def test_a_run_names_the_versions_it_worked_with(agents):
    store = recorded(agents)
    [root] = store.of("run")
    assert {"prompt:helper", "tool:look", "tool:refuse"} <= set(root["versions"])
    [prompt] = [v for v in store.versions if v.kind == "prompt"]
    # The words as they were, so a version can be read later.
    assert "be nice" in prompt.content and root["versions"]["prompt:helper"] == prompt.hash
    assert root["attributes"]["harness.version.prompt.helper"] == prompt.hash
    [loaded] = [row for row in store.of("tool") if row["tool_name"] == "load_skill"]
    assert loaded["attributes"]["gen_ai.skill.name"] == "decks"


def test_a_product_says_whose_run_it_is_and_what_it_works_with(agents):
    async def versions(context):
        return [Version("prompt", "mine", "abc", "words")]

    def owner(context):
        return TraceOwner("app", "person", "chat", "turn", {"product.plan": "gold"})

    store = recorded(agents, owner=owner, versions=versions)
    [root] = store.of("run")
    assert (root["user_id"], root["conversation_id"], root["run_id"]) == ("person", "chat", "turn")
    assert root["attributes"]["product.plan"] == "gold" and root["versions"]["prompt:mine"] == "abc"


def test_a_run_that_is_nobodys_leaves_nothing(agents):
    assert recorded(agents, owner=lambda context: None).rows == []


def test_what_goes_wrong_in_tracing_never_reaches_the_run(agents):
    def owner(context):
        raise RuntimeError("odd")

    assert recorded(agents, owner=owner).rows == []


def test_a_task_s_run_is_its_conversation_s(agents):
    store = Kept()
    run(agents, traces=TraceOptions(store=store), session="s1.task-9")
    assert {row["conversation_id"] for row in store.rows} == {"s1"}


def test_a_deleted_conversation_takes_what_waits_with_it(agents):
    store = Kept()
    run(agents, traces=TraceOptions(store=store), erase=True)
    assert store.rows == []
    assert store.erased == [(agents[1], "u1", "s1")]


def test_steps_wait_for_a_store_that_is_away_and_a_bad_one_is_let_go(agents):
    store = Kept()
    store.fail = OperationalError("select", {}, Exception("down"))
    tracing = run(agents, traces=TraceOptions(store=store)).tracing
    assert store.rows == []
    store.fail = None
    asyncio.run(tracing.writer.flush())
    assert store.rows


@pytest.mark.parametrize("error", [ValueError("odd"), IntegrityError("insert", {}, Exception("gone"))])
def test_steps_a_store_refuses_are_let_go(agents, error):
    store = Kept()
    store.fail = error
    tracing = run(agents, traces=TraceOptions(store=store)).tracing
    store.fail = None
    asyncio.run(tracing.writer.flush())
    assert store.rows == []


def test_a_version_is_what_it_says_and_nothing_else():
    v1 = tool_versions([{"name": "look", "description": "a", "parameters": {"x": 1, "y": 2}}])
    same = tool_versions([{"parameters": {"y": 2, "x": 1}, "description": "a", "name": "look"}])
    changed = tool_versions([{"name": "look", "description": "b", "parameters": {"x": 1, "y": 2}}])
    assert v1 == same != changed


def test_a_skill_s_version_is_its_own_files():
    class Plugin:
        name = "office"

        def __init__(self, content_hash, decks):
            Skill = type("Skill", (), {})
            self.skills = []
            for name in ("decks", "sheets"):
                skill = Skill()
                skill.frontmatter = type("F", (), {"name": name})
                self.skills.append(skill)
            self.content_hash = content_hash
            self.files = {"skills/decks/SKILL.md": decks, "skills/sheets/SKILL.md": b"sheets"}

    [decks, sheets] = skill_versions([Plugin("h1" * 16, b"one")])
    [changed, unchanged] = skill_versions([Plugin("h2" * 16, b"two")])
    assert (decks.key, sheets.key) == ("skill:office:decks", "skill:office:sheets")
    assert decks.hash != changed.hash and sheets.hash == unchanged.hash


SPAN = {
    "trace_id": "0af7651916cd43dd8448eb211c80319c", "span_id": "b7ad6b7169203331", "parent_span_id": None,
    "app_name": "helper", "user_id": "u1", "conversation_id": "s1", "run_id": "r1", "kind": "model",
    "name": "generate_content fake", "versions": None, "model": "fake", "tool_name": None, "tokens_in": 1,
    "tokens_out": 1, "tokens_cached": None, "cost_usd": None, "status": "error", "error_type": "X",
    "error_message": "no", "attributes": {"gen_ai.usage.input_tokens": 1},
    "texts": {"gen_ai.input.messages": ["h1", "h2"]},
    "started_at": datetime.datetime(2030, 1, 1, tzinfo=datetime.timezone.utc),
    "ended_at": datetime.datetime(2030, 1, 1, 0, 0, 1, 5, tzinfo=datetime.timezone.utc),
}


def test_a_kept_trace_goes_out_as_opentelemetry():
    line = otlp_line([SPAN], {"h1": '{"a":1}', "h2": '{"b":2}'})
    span = ExportTraceServiceRequest.FromString(to_protobuf(line)).resource_spans[0].scope_spans[0].spans[0]
    assert (span.trace_id.hex(), span.span_id.hex()) == (SPAN["trace_id"], SPAN["span_id"])
    assert span.end_time_unix_nano - span.start_time_unix_nano == 1_000_005_000
    attributes = {a.key: a.value for a in span.attributes}
    assert json.loads(attributes["gen_ai.input.messages"].string_value) == [{"a": 1}, {"b": 2}]
    assert attributes["gen_ai.usage.input_tokens"].int_value == 1
    assert span.status.code == 2


def test_sending_stops_at_a_refusal():
    asked = []

    def answer(request):
        asked.append(request)
        return httpx.Response(200 if len(asked) == 1 else 401)

    lines = [otlp_line([SPAN], {})] * 3
    with httpx.Client(transport=httpx.MockTransport(answer)) as client, pytest.raises(httpx.HTTPStatusError):
        send(lines, "http://tool/v1/traces", {"Authorization": "x"}, client)
    assert len(asked) == 2 and asked[0].headers["content-type"] == "application/x-protobuf"


@pytest.mark.skipif(not os.environ.get("HARNESS_TEST_DB"), reason="no Postgres")
def test_in_postgres_a_trace_is_kept_once_read_back_and_erased():
    schema = f"traces_{uuid.uuid4().hex[:10]}"

    async def go():
        engine = create_async_engine(
            os.environ["HARNESS_TEST_DB"], connect_args={"server_settings": {"search_path": schema}}
        )
        async with engine.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        try:
            store = SqlTraceStore(engine)
            texts = {"h1": '{"a":1}', "h2": '{"b":2}'}
            for _ in range(2):  # a write that came back as failed, and wasn't
                await store.write([SpanRow(dict(SPAN))], texts)
            other = {**SPAN, "conversation_id": "s2", "trace_id": "f" * 32}
            await store.write([SpanRow(other)], texts)
            for words in ("a", "b", "a", "c"):
                await store.write_versions([Version("prompt", "helper", words, words)])
            year = datetime.timedelta(days=365)
            period = (SPAN["started_at"] - year, SPAN["started_at"] + year)
            lines = [line async for line in store.lines(*period)]
            async with engine.connect() as conn:
                numbers = (await conn.execute(text("SELECT hash, number FROM agent_versions ORDER BY number"))).all()
            await store.erase("helper", "u1", "s1")
            left = [line async for line in store.lines(*period)]
            await store.erase("helper", "u1", None)
            async with engine.connect() as conn:
                rest = (await conn.execute(text(
                    "SELECT (SELECT count(*) FROM agent_spans) + (SELECT count(*) FROM agent_span_texts)"
                ))).scalar()
            return lines, [tuple(n) for n in numbers], left, rest
        finally:
            async with engine.begin() as conn:
                await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
            await engine.dispose()

    lines, numbers, left, rest = asyncio.run(go())
    assert len(lines) == 2 and json.loads(lines[0]) and "0af7651916cd43dd8448eb211c80319c" in lines[0] + lines[1]
    # Going back to the first wording is the first version again.
    assert numbers == [("a", 1), ("b", 2), ("c", 3)]
    assert len(left) == 1 and "f" * 32 in left[0]
    assert rest == 0
