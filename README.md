# nuvel-harness

The production layer around an agent built on [Google's Agent Development Kit](https://github.com/google/adk-python).
ADK gives you the agent loop. This package adds what a real product needs around it. It was
extracted from a production agent platform, where it runs every turn.

- **Runs that survive.** A run belongs to the service, not to the connection: it keeps going
  when the browser drops, resumes after a restart from the durable session, and can be steered
  mid-run ("send now") or stopped.
- **Model routing and retry.** A per-turn route (the person's own key, a fallback router), a
  retry policy that tells a rate limit from a quota from a bad request, and a context-overflow
  path that masks old tool results and tries once more.
- **Context management.** Compaction, masking of old tool results, prompt-cache hints and a
  window budget, each a plugin with its own settings.
- **Traces.** Every run keeps what it did, step by step, with the versions of its prompt,
  skills and tools, as OpenTelemetry any evaluation tool reads.
- **Usage metering.** Every model, tool and compaction call is priced and written to a ledger,
  including the attempts a retry or a fallback made.
- **Approval.** Tools with effects pause the run and ask the person; a policy and a classifier
  decide what can run unasked, a second question asks whether the person asked for the call in
  their own messages, and the gate stops asking after a few refusals in a row.
- **Tables.** An agent collects a tool's whole paged list outside the prompt and queries it with
  SQL, so a small model answers from thousands of records without reading them.
- **Tools and plugins.** A tool gateway that lists large toolsets in a catalog and loads them on
  demand, background tasks that report back, `ask_person`, a plan the agent keeps, MCP Apps
  pages, conversation files, loop guards and a run ceiling.
- **Voice.** Endpointing, clip transcription and sentence-by-sentence speech, with usage tallied.

## Install

Python 3.13 or later.

```bash
pip install "nuvel-harness @ git+https://github.com/Folken2/nuvel-harness"
```

This installs the latest `main`. A product pins a commit instead (`...nuvel-harness@<sha>`),
so an update is a change it makes on purpose. What changed is in [CHANGELOG.md](CHANGELOG.md).

## Use

A product names itself and its file layout once, at start-up, then imports what it needs from
each package. Every package lists its public names in `__all__`; those are the API.

```python
from harness import wire_names
from harness.files import FileLayout, set_layout
from harness.plugins import ApprovalPlugin, LedgerPlugin, LoopGuardPlugin

wire_names.use_namespace("myproduct")  # prefixes the keys it puts on events
set_layout(FileLayout(original="original/", output="output/", reading="markdown/",
                      tool_results="tool-results/", pages="app-pages/"))
```

For a whole product in two files, an agent and the service that runs it, see
[`examples/`](examples/), and [docs/build-an-agent.md](docs/build-an-agent.md) for a
walkthrough of building one.

## Docs

[docs/README.md](docs/README.md) is the index: one page per package (what it guarantees, what
it costs, how to configure it, how to test code that uses it), the walkthrough, and how the
harness relates to ADK.

The harness never reads the environment: settings are passed in, so one process can hold two
configurations and a test never depends on the shell it runs in.

## What a long turn costs

`benchmarks/long_turn.py` runs one conversation of three turns and sixty model steps through
the real ADK runner, with a scripted model and stand-ins for six connected servers of 25
tools each, and measures it three ways:

| Per conversation | Plain ADK | With the harness | Harness, lean tool results |
| --- | ---: | ---: | ---: |
| Prompt tokens sent | 40.4 million | 4.93 million | 3.71 million |
| Input tokens billed, with a prompt cache | 5.51 million | 1.51 million | 1.12 million |
| Largest single prompt | 1,284,000 | 139,000 | 103,000 |
| Event-loop time per model step | 21.0 ms | 11.2 ms | 11.5 ms |
| Bytes per streamed chunk | 360 | 361 | 361 |

The model and the tools are scripted, so the times are the loop's own work (on one machine:
compare the columns, not the milliseconds) and the tokens are what would be sent. Whether a
model works as well with a smaller prompt is a question for an eval with a real one. Lean
tool results are off unless a product turns them on ([docs/context.md](docs/context.md)).
Most of the difference from plain ADK is the tool gateway, which declares a few tools at a
call where ADK declares all 150, and the masking of old tool results.

`benchmarks/check.py` is what to run after a change. It measures the harness's two columns
and the scripted business tasks below, and compares them with the committed baselines:

```bash
.venv/bin/python benchmarks/check.py                  # the sizes, against the baseline
.venv/bin/python benchmarks/check.py --update         # a meant change: record the new figures
.venv/bin/python benchmarks/check.py --against main   # against another commit, times too
```

The sizes (prompt tokens, billed tokens, the largest prompt, a chunk's bytes) come out the
same on every machine, so the check fails when one is past half a percent from the
baseline, either way. Times can only be compared on one machine: `--against` measures the
other commit there too, turn about with yours.

## Business tasks

`benchmarks/business/` has thirteen office tasks over a made-up company's apps, each with one
right answer. A scripted model does them through ADK, LiteLLM and real HTTP to a stand-in
provider, so nothing is paid and the figures are the same at every run. With 1,600 invoices:

| All thirteen tasks | Plain ADK | With the harness | With its tables |
| --- | ---: | ---: | ---: |
| Prompt tokens sent | 33.7 million | 13.2 million | 0.43 million |
| Input tokens billed | 33.7 million | 4.27 million | 0.17 million |
| Largest single prompt | 621,000 | 165,000 | 18,000 |
| Tasks answered with records out of the model's sight | 0 | 7 | 0 |

Plain ADK is measured with its prompt cache off, as it comes. The same script makes the
provider fail in twelve ways, from a rate limit to a lost tool call: a run of plain ADK gets
over four of them, one with the harness over eleven.

How well a model judges takes a real one. On the held-out tasks, thirty runs in a column:

| | Haiku 5.5, before tables | Haiku 5.5, with them | DeepSeek V4.1 Flash, before | DeepSeek V4.1 Flash, with them |
| --- | ---: | ---: | ---: | ---: |
| Tasks passed | 23/30 | 30/30 | 29/30 | 30/30 |
| Whole task, median | 29 s | 15 s | 52 s | 25 s |
| Cost per task | $0.0089 | $0.0039 | $0.0106 | $0.0031 |

The gap grows with the data. The full tables, the large models' figures, what still fails and
how far to trust all this are in [its README](benchmarks/business/README.md).

## Design rules

The test suite enforces the first three:

- **The public API is each package's `__all__`.** A module inside a package can move without a
  product noticing. Every public function and method is fully typed.
- **Every module imports first, alone, in a fresh process.** An eager re-export can't close an
  import cycle that only one import order would hit.
- **No environment reads** anywhere in the package.
- **ADK through the hooks it gives subclasses**, never a patch, so an ADK upgrade stays a
  version bump. The two places that rely on ADK's internals are pinned by tests. Where the
  harness ships its own piece beside an ADK built-in, and why, is in [docs/adk.md](docs/adk.md).
- **Plugin order is behaviour.** A plugin that returns a value from a callback replaces what
  runs next, so which plugins may return one, and which pairs must run in order, is a
  deliberate list; every other plugin returns nothing and can stand anywhere.

## Development

```bash
python3.13 -m venv .venv
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest
```

## License

MIT. See `LICENSE`, and `NOTICE` for the libraries it builds on and the open-source
agent harnesses it adapts code from or takes ideas from.
