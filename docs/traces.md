# Traces

What each run did, step by step: the run, the agent's turn, every model call and every tool
call, with its text, tokens, cost, errors, and the version of the prompt, skills and tools it
ran with. An agent built on `create_service` has them from its first run, with nothing to
set. They are OpenTelemetry's, so a tool that reads OpenTelemetry (Phoenix, Opik, Langfuse
and others) takes them, to look at or to run evaluations on.

## Where they are

In the session database, in three tables the service makes itself:

| Table | What a row is |
| --- | --- |
| `agent_spans` | One step: `kind` is `run`, `agent`, `model`, `tool` or `other`. Whose, when, tokens, cost, status, and OpenTelemetry's other attributes |
| `agent_span_texts` | One text of a conversation. A model call resends the conversation each time, so a step keeps hashes and each message is stored once |
| `agent_versions` | One version of a prompt, skill or tool, numbered |

With sessions in memory there is no database, and nothing is kept.

## What it guarantees

- **A run never waits for its trace.** Spans are queued as they end and written about two
  seconds later, off the run's path. Nothing that goes wrong in tracing reaches a run.
- **A database that is away** has up to 300 spans wait for it; past that they are lost.
- **Deleting a conversation or a person** (`add_erasure_routes`) deletes their traces, those
  not written yet included.
- **A run that can't be kept is left alone**: one whose owner the product doesn't know.
- **Images and files are never in a trace.** A text past 400,000 characters is cut.

## Versions

A version is its content's hash, so nobody raises a number by hand, and going back to an old
prompt is its old version again. A run's row lists all of them: `{"prompt:assistant": "...",
"skill:office:decks": "...", "tool:search": "..."}`. By default:

- `prompt`: each agent's instruction. One a function writes isn't known: say its version
  with `TraceOptions.versions`.
- `skill`: each skill of the turn's plugins, from a `PluginSkillToolset`. A skill the run
  loaded is `gen_ai.skill.name` on its `load_skill` step.
- `tool`: each tool a model call offered, its description and parameters.

## Configure it

`ServiceOptions.traces` takes a `TraceOptions`, or `None` to keep no traces.

```python
from harness.service import ServiceOptions
from harness.traces import TraceOptions, TraceOwner, Version, digest


def owner(context):
    turn = context.session.state.get("turn")
    if turn is None:
        return None  # not kept
    return TraceOwner(app_name=context.session.app_name, user_id=turn["person"],
                      conversation_id=turn["chat"], run_id=turn["run"])


async def versions(context):
    return [Version("prompt", "assistant", digest(PROMPT), PROMPT)]


ServiceOptions(agents_dir="agents", traces=TraceOptions(text=True, owner=owner, versions=versions))
```

| Field | Default | What it is |
| --- | --- | --- |
| `store` | the session database | Where they go: a `SqlTraceStore` over another database, or a `TraceStore` of the product's |
| `text` | `True` | Whether a step keeps its text. Off, only known fields are kept: names, ids, tokens, errors' types |
| `owner` | the session's | Whose run it is |
| `versions` | instructions and skills | What a run works with, besides its tools |

A product that migrates its own tables makes the same columns and passes
`SqlTraceStore(engine, create=False)`. `ids` is the type of its id columns, and `begin` what
each transaction says first.

## Send them to a tool

**As they happen**: set OpenTelemetry's own `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` and
`OTEL_EXPORTER_OTLP_HEADERS` on the service. **With `text` on and a database to
keep it, the tool gets the text too**: turn `text` off if it may not leave. A step's cost
is known after it ends, so only kept traces have it.

**What is kept**:

```python
with httpx.Client() as client:
    lines = [line async for line in store.lines(since, until)]
    send(lines, "http://localhost:6006/v1/traces", {}, client)
```

## Reference

`harness.traces`:

| Name | What it is |
| --- | --- |
| `TraceOptions(store, text, owner, versions)` | What a service's traces keep, and where |
| `TraceOwner(app_name, user_id, conversation_id, run_id, attributes)` | Whose run a trace is |
| `owner_of_session(context)` | The session's own: the default |
| `Version(kind, name, hash, content)`, `digest(text)` | One version, and the hash that names it |
| `versions_of_agent(context)`, `skill_versions(plugins)` | The default versions, and those of skills |
| `SqlTraceStore(engine, *, create, ids, begin)` | Traces in Postgres: `write`, `write_versions`, `erase`, `lines` |
| `TraceStore`, `SpanRow` | What a store of the product's takes |
| `send(lines, url, headers, client)` | Sends kept traces over OTLP, as protobuf |
| `Tracing` | A service's tracing (`Service.tracing`) |

`harness.plugins.TracePlugin` names each run; `create_service` adds it.
