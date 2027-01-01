# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html). The public API is each package's
`__all__`; a change that renames or removes one of those names is a breaking change.

## [Unreleased]

A long turn costs less: less of the event loop's time per model step, smaller streamed
events, fewer model round trips before a tool on the list is called, and, with lean tool
results on, a smaller prompt.
`benchmarks/long_turn.py` measures it on a scripted conversation of sixty model steps; the
figures below are from it, before and after.

### Fixed

- **A tool call whose arguments aren't JSON no longer ends the run.** ADK reports it as
  `MALFORMED_FUNCTION_CALL`, an error, at the first one. `BadRepliesPlugin` tells the model
  what was wrong and asks for the call again, twice running at most; then the error stands.
- **How often a reply is unusable can be counted.** A cut, empty, malformed or written-out
  reply carries its kind (`wire_names.BAD_REPLY`), and the ledger keeps it as
  `details.bad_reply`. A bad reply asked again for with no usage reported is now settled.
- **A streamed reply that breaks off part-way can be asked for again.** It ended the run with
  half a reply. `harness.routing.AskAgainLiteLlm` takes the place of ADK's `LiteLlm` and asks
  again, as many times as it is told. The new reply's first event carries
  `wire_names.ANSWER_RESTARTED`, where a client drops the text of the half before it.
- **A model call kept warm with no answer ends.** `request_timeout_seconds` is the longest
  gap between bytes, and a router that sends comment lines while its provider is stuck
  never reaches it: the call held its run for as long as the router waited. Two limits on
  what was said, both off by default: `ClientSettings.quiet_stream_seconds`, the wait for a
  streamed answer's first chunk and between two, and `whole_answer_seconds`, the whole of an
  answer that isn't streamed (`harness.routing.said_in_time`). `no_answer_limits_for` names
  the models that take neither: an adapter that hands over a tool call only once it is
  whole says nothing while a long one is written.
- **A request that timed out with no other route is sent once more.** It only fell back,
  so a model reached on one route ended its turn at the first stall. With a fallback it
  still falls back at once.
- **A transport's own error is sorted like LiteLLM's.** A timeout or a failed connection
  that reached the client as httpx or Python raised it was "other", and given up.
- **LiteLLM's own retries are off for every request.** With `litellm.num_retries` set
  anywhere in the process, a failing request went out that many more times inside one
  ledger attempt, each a whole time limit for an API that stalls.
- **A Stop has a deadline.** A stopped run ended when ADK had unwound, which nothing
  bounded: a step that never came back left the session refusing new runs until a
  restart. The run's task is now cancelled 30 seconds after the Stop, and the run ends as
  stopped 5 seconds later whatever the task does.

- **A retry whose wait reached `max_wait` is made.** The random spread went on after the cap,
  so about half of such waits came out longer than the most allowed and the call was given up.

- **A call lost on the way to the harness no longer ends the turn.** Behind the tool gateway,
  a model that calls a loaded tool by its own name is calling a tool the request doesn't
  declare. Some providers drop such a call, so the reply is empty, or pass it on as text, and
  asking again gave the same. From a run's first lost call the gateway declares its loaded
  tools for the rest of the run.

- **A steering message is stored after the event it follows.** It was stamped one
  microsecond after that event, which a float can't hold exactly: about one time in twenty,
  a store that keeps microseconds (ADK's on Postgres) rounded both to the same one and read
  them back in either order. The step is now two microseconds.
- **`/health` says whether the session database answers.** ADK's app registers a `/health`
  of its own that answers 200 whatever happens, and it matched first, so the harness's was
  never reached. `create_service` now takes ADK's off. The harness's answers 503
  `{"status": "down", "database": "down"}` when the session database doesn't answer
  `select 1` within `HEALTH_TIMEOUT_SECONDS` (3 s), and logs only the error's type.
- **A model call that saved files reaches a run's readers once.** ADK's `/run_sse` sends an
  event that has both content and an `artifact_delta` in two halves with the same id, and
  both carried the call's usage and metadata: a reader adding up a run's events counted
  every call that masked older results twice, with its cost. The second half now keeps the
  event's id, author, invocation and actions and drops the model call's fields
  (`harness.runs.split_events`).
- **Prompt-cache writes reported in LiteLLM's nested field are counted.** ADK reads a
  cache write only at the top of the usage, so a provider or router that reports it in
  `prompt_tokens_details.cache_write_tokens` had none recorded: the ledger priced writes
  as plain input and the turn's cache line showed nothing written. Every request through
  `MeteredLiteLLMClient` now has the count where ADK reads it, whole or streamed
  (`harness.ledger.cache_writes`).

### Added

- **A run that has gone quiet is named in the log** (`ServiceOptions.quiet_run_seconds`,
  `harness.runs.quiet_watch`): one warning for a running run that has produced no frame for
  that long, since the health check and the session say nothing of it. Nothing is ended.
- **A conversation can be compacted when the person asks** (`service.add_compact_route`,
  [docs/context.md](docs/context.md)): `POST /runs/.../compact` turns it into a
  summary up to the last reply, which stays word for word, and says how much the summary took
  the place of. `RunRegistry.held` keeps runs off the session meanwhile. `Service` now also has
  `sessions`, the store its run routes read.
- **An agent can work over a whole list without reading it** (`harness.tables`,
  [docs/tables.md](docs/tables.md)). `collect_records` calls a list tool through all its
  pages and keeps the records as a table; `query_records` runs a read-only SELECT over the
  tables. The records never enter the prompt. A spreadsheet's rows are read as records under
  its header row. A product says which calls may be collected
  (`may_collect`): they don't pass the approval gate. `find_tool` collects from tools no
  toolset lists, such as a router's, and `forget` drops an erased conversation's tables
  (`add_erasure_routes(..., forget=[tables.forget])`).
- **A tool call written out as text is asked for again**, not left as the answer
  (`BadRepliesPlugin`, [docs/replies.md](docs/replies.md)).
- **A benchmark on business tasks** (`benchmarks/business/`): thirteen tasks over a made-up
  company's apps, each with one right answer. `scripted.py` does them with no model to pay,
  through real HTTP to a stand-in provider: prompt and billed tokens, records out of the model's
  sight, and which of a provider's faults a run gets over. `benchmarks/check.py` and CI compare
  it with a committed baseline. `run.py` asks real models, by hand.

- **Sources an answer can cite** (`harness.sources`, `SourcesPlugin`). A product's
  extractors turn a tool's result into source records; each source gets a number that
  stays the same for the whole conversation, the model reads the numbers at the start of
  the result, the client gets the records on the call's event, and a final answer's `[n]`
  markers are checked against the numbers that exist. See `docs/sources.md`.

- **The model can see its run's limits.** `RunMeterPlugin` adds one line after each tool
  step with the steps, time and cost the run has used of the limits `RunLimits` enforces,
  from the point where half of one is used,
  so the model can plan to finish within them rather than be paused. The line is last in the
  request, past its cache point, and never sent again, so no cached prefix is lost: the
  benchmark bills 0.3% more input tokens, with the same cache reads and cache breaks.
  `MeterSettings` (in `harness.runs`) picks what it shows. `RunLimits.standing(run_id,
  state)` returns a run's usage and ceiling.
- **The prompt cache holds across steps that change the end of a request.** A request
  that ends in messages after its last tool result (a picture or file attached for one
  step, a note) has its moving cache point on that tool result, so the next request reads
  it back. A third point marks where the previous step ended, so a step of many parallel
  calls, past a provider's lookback, still reads the previous write
  (`harness.context.cache_points`).
- **A turn's cache use per model** in the turn timing log: a `turn cache:` line with each
  model's calls, prompt, cached and written tokens and hit rate.
- **The prefix watch names the message where history changed**, by role and kind
  (`was=user:text+image now=user:text`).
- `harness.ledger.current_run_ledger` and `harness.runs.own_messages` are public.

- **Every agent keeps traces** (`harness.traces`, [docs/traces.md](docs/traces.md)): what
  each run did, step by step, with its text, tokens, cost, errors and the versions of the
  prompt, skills and tools it ran with, as OpenTelemetry spans. `create_service` turns them
  on, in three tables it makes in the session database; `ServiceOptions.traces=None` turns
  them off. With `TraceOptions.text` on (the default), a service that already sends
  OpenTelemetry to a tool sends the messages with it.
- `ClientSettings.lean_tool_results` (default `False`): each request's tool results go to
  the model as the text their tools wrote, without the JSON envelope around it or a second
  copy of the same data as `structuredContent`. Only the request changes, nothing a tool
  said is dropped or reworded, and the same result goes out the same way at every call
  ([docs/context.md](docs/context.md)). On the benchmark: 24% fewer prompt tokens and 25%
  fewer billed input tokens than with it off. It changes what the model reads, so check
  it with your own evals before turning it on.
- `benchmarks/long_turn.py`: loop time, time inside the harness, streamed bytes, prompt
  tokens, billed input tokens and cache breaks of one long conversation, for plain ADK,
  for the harness, and for the harness with lean tool results.
- `benchmarks/check.py` and `benchmarks/baseline.json`: the benchmark as a check to run
  after any change. The sizes it measures (prompt tokens, billed input tokens, the largest
  prompt, a streamed chunk's bytes) are the same on every machine, so they are compared
  with the committed baseline and a difference past half a percent fails, either way;
  `--update` records a meant change. `--against <commit>` measures that commit on the same
  machine and compares the loop's time too. CI runs the check against the baseline.
- Modules inside the package, none of them part of the public API: `call_memory` (what a
  plugin keeps of a model call from its request to its reply), `once_per_object` and
  `once_per_text` (a reading kept beside what it was read from), `result_text` (a tool
  result as text, read once) and `context/lean_results`.

### Changed

- **An empty reply is asked again up to three times in a run**, not once
  (`BadRepliesPlugin(asks=3)`).

- **Nothing is written to session state before a model call.** `PlanFieldPlugin` and
  `BadRepliesPlugin` kept three `temp:` keys there, the declared tools' schemas among
  them, and ADK copies such state onto every chunk of a streamed reply. They keep it in
  memory now. A streamed chunk on the benchmark went from 14,881 bytes to 392 (plain
  ADK's is 360). **`run_state.ALL` has four keys, not seven**:
  `run_state.PLAN_FIELD_TOOLS`, `TOOL_SCHEMAS` and `CALL_STREAMED` are gone, and a product
  that lists the harness's keys by name or by count changes with it.
- **A tool result is read once.** Masking old results, the loop guard and the prefix watch
  each wrote every result of the run out as text at every model call. What a result reads
  as (its text's length, start and digest) is now worked out once and kept beside it. Keys
  of masked results and the names of their saved copies are unchanged. `Result` (in
  `context/old_results.py`) holds `chars` and `preview` and reads `text` on demand.
- **The tool gateway's search loads fewer tools that don't answer it.** Names are read as
  their words however a server wrote them, a word few tools have counts more than one most
  have, filler words are left out, and only matches near the best are loaded. On the
  labelled set in `tests/tool_search_cases.py` (134 tools, 50 searches): a fitting tool
  loaded for 49 searches and 175 tools loaded in all, where counting words found 47 and
  loaded 226.
- **Loading a tool no longer changes the tools a model is declared.** A provider caches a
  prompt in the order tools, system, messages, so a declaration added at a load started
  the cache over for the whole conversation. Loaded tools are now called through one
  declared tool, `call_tool(name, arguments)`, and `find_tools` answers with each loaded
  tool's name, description and parameters, a message cached like any other. The model's
  `call_tool` call is turned into the real tool's before the approval gate, so the gate,
  the events and the ledger see the tool by its own name; each request turns those calls
  back into `call_tool` ones, the same way every time. On the benchmark: input tokens
  billed with a prompt cache 1,508,030 to 1,219,720 (-19%), tokens written again after a
  tool load 265,304 to 7,249, calls that lost the cache 9 to 6. The gateway's declared
  tools and docstrings changed, so a product's snapshot of them changes.
- **A call to a tool on the list that isn't loaded loads it.** It is answered
  `not_loaded_yet` with the tool's parameters, and the model's next step calls it through
  `call_tool`: one model step where the old `not_loaded` answer, which sent the model to
  `find_tools`, took two. The status `not_loaded` is no longer returned.
- **The approval gate asks its two questions at once** where the second is asked whatever
  the first answers (after outside content was read, for a call that gets a card when it
  asks). The person waits for the slower of the two, not for both in a row. The same calls
  are made.
- `DescribedTool` and `DescribedLongRunningTool` rewrite a declaration once per tool, not
  at every model call; the tool gateway works out which tools it holds back once per run;
  an oversized result is measured once; the prefix watch digests a tool's declaration
  without turning it into a dict first.
- On the benchmark, on one machine: the event loop's time per model step went from 25.8 ms
  to 11.2 ms (plain ADK's is 21.0 ms: it declares every tool at every call), and the part
  of it inside the harness's own code from 21.0 ms to 3.2 ms. With lean tool results off,
  the prompt is about what it was: prompt tokens went from 4.76 million to 4.85 million,
  billed input tokens from 1.44 million to 1.47 million and the largest single prompt from
  130,000 tokens to 139,000. `find_tools` answers are shorter, so two requests stay just
  under the masking trigger and their batches are masked one call later. With lean tool
  results on, 3.70 million, 1.10 million and 105,000. Of that last bill, 36% is content
  sent for the first time, 28% the cached start of each call, 19% content written again
  after a tool was loaded and 16% after a batch of results was masked.

## [0.1.0] - 2026-12-03

The first release: the production layer around an agent built on Google's Agent Development
Kit, as one `harness` package for Python 3.13 or later. Each package below has a page in
[docs/](docs/README.md).

### Added

- `approval`: a gate that pauses a run on tools with effects and asks the person, with a
  policy, a classifier for what can run unasked, a check of whether the person asked for the
  call in their own messages, and a stop after a few refusals in a row.
- `auth`: `TokenCheck` for the short-lived HS256 token a web app signs per call, with secret
  rotation, and `TokenGate`, ASGI middleware that checks it, the call's permission and a
  bound request body before the app.
- `billing`: rates, units and totals for pricing model, tool and per-unit calls.
- `clients`: `post_capped`, an HTTP post whose answer is read only up to a size.
- `context`: compaction, masking of old tool results, prompt-cache hints, progress reminders,
  a window budget, and telling a too-long request apart by its error.
- `files`: the conversation's files as a tool, their layout, and safe edits and patches.
- `ledger`: every model, tool and compaction call priced and written to a usage ledger,
  retries and fallbacks included.
- `library`: plugins read from an archive or a repository, checked against their manifests
  and skills, hashed and kept in a canonical form, and marketplace files.
- `plugins`: the ADK plugins that apply the rest to a run, among them approval, the ledger,
  loop guards and pauses, steering, tool-result limits, turn logs and timing.
- `replies`: repair of a reply the model cut off or wrote with broken arguments.
- `routing`: a per-turn route with the person's key and a fallback, and a retry policy that
  tells a rate limit from a quota, a refusal, a timeout and an overflow.
- `runs`: runs that belong to the service, survive a dropped connection and a restart, and can
  be steered or stopped; background tasks that report back; the loop guard.
- `service`: the FastAPI service that runs an agent, its stores, and erasure routes.
- `tools`: a person's MCP servers under time limits and address rules, a gateway that loads
  large toolsets on demand, MCP Apps pages, plugin skills and connectors, `ask_person`, a
  plan, background-task tools and an advisor model.
- `voice`: endpointing, clip transcription and sentence-by-sentence speech, with usage tallied.
- Modules at the top: `wire_names` (the keys a product's events carry, under its own
  namespace), `run_state`, `engine_limits`, `erasure` and `agent_without_identity`.

[0.1.0]: https://github.com/Folken2/nuvel-harness/releases/tag/v0.1.0
