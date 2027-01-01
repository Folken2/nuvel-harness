# Plugins

Everything the harness does during a run reaches ADK as a `BasePlugin`: a plugin, not an
agent callback, so it holds for every agent and every tool, the person's connected apps
included. A product picks the plugins it wants and lists them on its `App`. It imports them
`from harness.plugins import ...`; the names are below. Most plugins hold only the
callbacks: the logic lives in another package, linked from each entry.

## Order is behavior

ADK calls each callback on the plugins in list order, and stops at the first plugin that
returns a value: that value replaces what would run next (the model call, the tool call, the
response or the result), and plugins later in the list never see that callback. So:

- **Plugins that may return a value:** `ApprovalPlugin`, `BadRepliesPlugin`,
  `CacheUsagePlugin`, `CheckpointPlugin`, `HandBackPlugin`, `LoopGuardPlugin`, `LoopPausePlugin`, `RunLimits`,
  `ToolResultLimitPlugin`, and the tool gateway's plugin (`ToolGateway.plugin()`, see
  [tools](tools.md)).
- **Every other plugin returns nothing** from every callback and changes things in place, so
  it can stand anywhere the constraints below allow.

The constraints, each stated in the plugin's source:

| Plugin | Must come |
| --- | --- |
| `LoopPausePlugin` | right after `RunLimits`, and before anything that prepares the next model call (such as `SteeringPlugin`) |
| `SteeringPlugin` | after `RunLimits`, so a call the ceiling refuses doesn't use up the person's message |
| `HandBackPlugin` | after `SteeringPlugin` (the task's report goes into the history before the call it handed back) and after `RunLimits` |
| `BadRepliesPlugin` | right after `PlanFieldPlugin`; before `ApprovalPlugin`; before the ledger, cache-usage and log plugins, so they see the repaired reply |
| `LoopGuardPlugin` | after `BadRepliesPlugin`, and before `ApprovalPlugin` (a call that won't run is never put to the person) |
| `CheckpointPlugin` | after `RunLimits` (it adds to the budget that one starts), `BadRepliesPlugin` (it answers the review's note), `LoopGuardPlugin` and `LedgerPlugin` (a reply is settled before its review's call); before `ApprovalPlugin` (a held deliverable is never put to the person or recorded as run) and `ToolResultLimitPlugin`. A `ToolLedgerPlugin` after it times a tool with the plan's consultation in it |
| tool gateway plugin | before `ApprovalPlugin`; after `PlanFieldPlugin` (a `call_tool` answer keeps only its `name` and `arguments`, so the plan is lifted first) and before `LoopGuardPlugin` and `BadRepliesPlugin`, which read a call by its tool's name |
| `ToolLedgerPlugin` | right after `ApprovalPlugin` (a held or denied call is not recorded as run), and before `ToolResultLimitPlugin` |
| `LedgerPlugin` | before `CacheUsagePlugin`, and after any plugin of the product's that puts the provider's reported cost on the response's `custom_metadata` |
| `ProgressReminderPlugin` | after every plugin that rewrites or adds to the request's messages (`SteeringPlugin`, `OldResultsPlugin`, `ContextBudgetPlugin`), so it counts what the model will see; before `PrefixWatchPlugin` |
| `PrefixWatchPlugin` | last among the before-model callbacks, after every plugin that changes the request, except `RunMeterPlugin` |
| `PromptPartsPlugin` | after every plugin that changes the request, except `RunMeterPlugin`; beside `PrefixWatchPlugin`, in either order |
| `RunMeterPlugin` | after `PrefixWatchPlugin`, and after `RunLimits` and every plugin that adds to the request's messages, so the meter is the last message. The watch compares requests without it: the meter lies past the cache point and is never sent again |
| `SourcesPlugin` | before `ToolResultLimitPlugin`, so the numbers are at the start of a result before it is cut |
| `ToolResultLimitPlugin` | last: any after-tool callback after it would miss every result it changes |

One order that meets all of them:

```python
from harness.plugins import (
    ApprovalPlugin,
    BadRepliesPlugin,
    CacheUsagePlugin,
    LoopGuardPlugin,
    LoopPausePlugin,
    PlanFieldPlugin,
    PrefixWatchPlugin,
    ProgressReminderPlugin,
    RunLimits,
    RunMeterPlugin,
    SteeringPlugin,
    ToolResultLimitPlugin,
    TurnLogPlugin,
)
from harness.context import ReminderSettings
from harness.runs import LoopSettings, MeterSettings, loop_guard


def plugins(approval: ApprovalPlugin) -> list:
    loop = LoopSettings(note_at=3, stop_at=5)
    limits = RunLimits(max_seconds=600, max_cost_usd=2.0, max_steps=60, last_call_tokens=400)
    return [
        limits,
        LoopPausePlugin(loop),
        SteeringPlugin(),
        PlanFieldPlugin(),
        BadRepliesPlugin(notes={loop_guard.KIND: loop_guard.NOTE}),
        LoopGuardPlugin(loop, ask_tool="ask_person"),
        # CheckpointPlugin goes here when the product turns checkpoints on (tools.md).
        approval,
        # LedgerPlugin and ToolLedgerPlugin go here (ledger.md), ToolLedgerPlugin first.
        CacheUsagePlugin(),
        TurnLogPlugin(),
        ProgressReminderPlugin(ReminderSettings(speaking_tools=frozenset({"ask_person"}))),
        PrefixWatchPlugin(),
        RunMeterPlugin(limits, MeterSettings()),
        ToolResultLimitPlugin(max_chars=80_000, reader="read_document"),
    ]
```

## The plugins

Each entry: what it does, the callbacks it implements, and whether it may return a value.

### `ApprovalPlugin(gate)`

Asks the person before a tool with effects runs. Its `before_tool_callback` returns the
gate's answer in place of a call it holds or denies. See [approval](approval.md).

### `BadRepliesPlugin(notes=None, asks=3)`

Repairs tool-call arguments the schema settles, holds every call of a reply cut at the
output limit, and asks the model again after an empty reply or a call written as text (at
most `asks` times in a run each), a dropped cut call (once) or a call whose arguments aren't
JSON (twice running). Each such reply carries its kind under `wire_names.BAD_REPLY`. `notes`
maps further note kinds to their text, for a product plugin that adds its own note
(`agent_note.add_note`); a note written for one reply (`CheckpointPlugin`'s review) is
answered with its text, kept by the id of the call `add_note` made, so a call the model
writes under the note's name never gets its own text back. `LoopGuardPlugin` is one: pass
`notes={loop_guard.KIND: loop_guard.NOTE}` with it, or its note call is answered with the
empty-reply note. Callbacks: `before_model_callback` (rewrites the request so the
provider never sees a note call), `after_model_callback` (in place), `before_tool_callback`,
`after_run_callback`. Returns a value: from `before_tool_callback` only, to answer a note
call or refuse a held call. What it needs of a call's request when the reply comes (the
tools the reply's calls are read against) it keeps in its own memory, not in session state,
and a tool's schema is read only for a call the reply makes. See [replies](replies.md).

### `CacheUsagePlugin()`

Copies the provider's prompt-cache write count (`cache_creation_input_tokens` on the usage
object, which doesn't survive event serialization) into the response's `custom_metadata`
under `<namespace>_cache_write_tokens`, so it is saved with the event. Callback:
`after_model_callback`. Returns a value: yes, the response, whenever there is a write count
to copy; so it ends that callback's chain and goes after the plugins that read the response.

### `CheckpointPlugin(advisor, settings, is_heavy, limits=None)`

Consults the advisor at the plan and the review of a heavy turn, through the turn's
`AdvisorToolset` and within its budgets. See [tools](tools.md). Callbacks:
`after_tool_callback` (adds the plan's guidance to a result, in place),
`before_tool_callback` (holds a deliverable's first call for the review),
`after_model_callback` (adds the review's note to an answer, in place),
`before_run_callback` (gives a resumed run's ceiling back what its checkpoints cost),
`after_run_callback`. Returns a value: from `before_tool_callback` only, the held call's
review. What a run has passed and what it cost it keeps in session state, one key
per point (`advisor_checkpoints:plan`, `advisor_checkpoints:review`); in memory, the
points started in each open run, dropped when it ends.

### `ContextBudgetPlugin(window_of_turn, settings)`

Before each run, sets the run's own compaction threshold from the window of the turn's
model. `window_of_turn` reads the window from the session state (`window_of` helps);
`settings` is a `WindowSettings`. With compaction off, or no token threshold, it does
nothing. Callback: `before_run_callback`. Returns nothing. See [context](context.md).

### `HandBackPlugin()`

Makes the call a background task handed back as the parent run's next step, in the model's
place, so the approval gate asks the person about it ([runs](runs.md)). Needs the gate's
`hand_back=True`. Does nothing in a task, or outside a run the routes drive.
Callback: `before_model_callback`. Returns a value (the call) when one is waiting.

### `LedgerPlugin(read_start)`

Starts the run's ledger state from the turn's state (`read_start`), settles each model call
from its final response, records a failed attempt, and waits for the run's ledger writes at
the end. With no ledger writer set, it reads nothing. Callbacks: `before_run_callback`,
`after_model_callback`, `on_model_error_callback`, `after_run_callback`. Returns nothing.
See [ledger](ledger.md).

### `LoopGuardPlugin(settings, exempt=(), ask_tool=None)`

Counts repeated tool calls (the same call, or a cycle of up to three) from the run's events.
At `note_at` repeats the reply gets a note for the model; at `stop_at` the call is held and
its answer tells the model to ask the person with `ask_tool`. With no `ask_tool`, or in a
background task, the call is refused instead. `exempt` names tools whose repeats never
count; the note call and `ask_tool` never count. Callbacks: `after_model_callback` (in
place), `before_tool_callback`. Returns a value: from `before_tool_callback`, for a held or
refused call. Keeps no state between callbacks. See [runs](runs.md).

### `LoopPausePlugin(settings)`

After a repeated call was refused where nobody could be asked, ends the run paused, with
reason `loop` in `<namespace>_paused`, the way a run at its ceiling ends. Callback:
`before_model_callback`. Returns a value: yes, the paused response, in place of the model
call. See [runs](runs.md).

### `McpAppPagesPlugin(limits, shows_pages)`

After an MCP tool call whose server attached a `ui://` page, fetches the page on the tool's
own connection, keeps it with the conversation and puts its reference on the call's event
under `<namespace>_pages`, keyed by call id. `shows_pages(server)` is the product's rule for
which servers may show pages; `limits` is a `PageLimits`. Anything that fails leaves the call
as an ordinary tool call. Callbacks: `after_tool_callback`, `on_event_callback`,
`after_run_callback`. Returns nothing. See [tools](tools.md).

### `OldResultsPlugin(settings, reader, fallback_threshold, never=())`

Before each model call, once the last call's prompt nears the compaction threshold, sends
older tool results as a 200-character preview and a note, in batches, saving each whole as a
conversation file first. Only the request changes. `reader` is the tool that reads a saved
copy; `never` names tools whose results always stay whole. Until the session has a mark and
the last prompt is under the trigger, it reads no result. Callback:
`before_model_callback`. Returns nothing. See [context](context.md).

### `PlanFieldPlugin()`

Lets the agent's own tool calls carry the plan: adds a plan field to their declarations,
and lifts it into a `todo_list` call after the reply. Callbacks: `before_model_callback`,
`after_model_callback` (in place), `after_run_callback`. Returns nothing. Which tools took
the field at a call is kept in its own memory, not in session state. Goes right before
`BadRepliesPlugin`. See [tools](tools.md).

### `PrefixWatchPlugin()`

Logs, for each model call, where its prompt first differs from the previous call's in the
same session: `none`, `instruction`, `tools`, `history`, or `first`. Anything but `none` and
`first` means the provider's cached prefix was lost from there on. It changes nothing.
Remembers the last request's digests for 512 sessions (`REMEMBERED_SESSIONS`) in process
memory; a restart logs `first` again. A digest is only ever compared with one made earlier
in the same process, and a tool result is digested once, not at every call it is still in
the request for. Callback: `before_model_callback`. Returns nothing.
See [context](context.md) and `tests/test_prefix_watch.py`.

### `PromptPartsPlugin()`

Measures what each model call's prompt is made of: the instruction, the tools, the summary
of older turns, the messages, and the tool calls with their results, in characters; pictures
and files as counts. The sizes go in the call's ledger row, as `details.prompt_parts`
([ledger](ledger.md)). The provider's token count is for the whole prompt, so a product
shares it out by these sizes, and each part is an estimate. No text is kept. Callback:
`before_model_callback`. Returns nothing; with no ledger on the run it does nothing. See
`tests/test_prompt_parts.py`.

### `ProgressReminderPlugin(settings=ReminderSettings())`

After `after_steps` tool-calling steps in a row with no words for the person (5 by
default), adds one short message to the request, right after the results of the last of
them, asking the model to tell the person what it has done and what comes next. One per
silent stretch: the count starts again when the model says something, calls one of
`speaking_tools`, or a user-role message with text comes in. Thinking doesn't count as words.

It is worked out again from the request on every call and put back at the same place, so
the messages before it never change and the provider's cached prefix stays good
(`tests/test_progress_reminder.py` checks this with `PrefixWatchPlugin`'s comparison). It
goes in the request only: the session, the transcript and a reload never see it. A
background task's run gets none unless `in_tasks=True`. The wording is `text`. Callback:
`before_model_callback`. Returns nothing. See [context](context.md).

### `RunLimits(max_seconds, max_cost_usd, max_steps, retry_budget_seconds=math.inf, costs=RunCosts(), last_call_tokens=0)`

The run's safety ceiling. Each model call and each tool call is a step; each call's cost (as
`costs` prices it) is added. Before each model call it checks steps, then cost, then time,
and a ceiling is reached at "equal or above" (60 steps allows exactly 60). At the ceiling:

- with `last_call_tokens > 0`, the run gets one last model call with tool calls turned off,
  its reply capped at `last_call_tokens`, and a note asking the model to say what was done
  and what is left. Any tool call in that reply is dropped, and the reply carries
  `<namespace>_paused` (`{"reason", "reached", "ceiling"}`, reason `steps`, `cost` or
  `time`);
- any call after that, or every call at the ceiling when `last_call_tokens` is 0, isn't made:
  the run ends with an empty response that carries the pause. Either way it ends as a
  finished run, not an error.

The ceiling is the one the turn's state carries under `costs.limits_key`
(`{"ceiling": {"steps", "costUsd", "seconds"}}`; a missing or non-positive value falls back),
else the values given here. On a resume, what the run already used is counted again from its
saved events, so a crash loop can't escape the ceiling. Before each model call it also hands
the call a retry window (the time left to the ceiling and `retry_budget_seconds` across the
run), which `KeyedLiteLLMClient` spends from; past the ceiling, no retries (see
[routing](routing.md)). Callbacks: `before_run_callback`, `before_model_callback`,
`after_model_callback`, `after_tool_callback`, `after_run_callback`. Returns a value: from
`before_model_callback`, the paused response.

### `RunMeterPlugin(limits, settings=MeterSettings(), clock=time.monotonic)`

Shows the model what its run has used of the limits `limits` (the app's `RunLimits`)
enforces, so it can plan to finish within them instead of finding out at the pause. It adds one line at the
end of the request, "Run meter (from the system, not the person): steps 12 of 60 (each
model call and tool call is one); time 4m 05s of 10m 00s; cost $0.42 of $2.00. Plan your
work to finish within these limits." It counts what `RunLimits` counts, under the turn's own ceiling when one
arrived in its state.

The line changes at every call, so it is placed where it never costs a cached prefix:

- **Last, in the request only.** The session never holds it, and the next request doesn't
  send it again, so no message before it ever changes.
- **Only after tool results**, or after user messages that follow them. The model client
  then puts the moving cache point on the last tool result, ahead of the meter
  (`context/cache_points.py`), and ADK's Gemini cache leaves the last batch of user
  messages uncached. The meter is read at full price on its call and is never written to
  the cache. A request that ends in the person's message gets no meter, because there the cache
  point would sit on it.
- **Not on the run's last call** (tools turned off by `RunLimits`), and not in a
  background task's run when `in_tasks=False`.

`tests/test_run_meter.py` writes each request in a provider's format through LiteLLM and
checks the point is on the last tool result and the next request sends the same bytes up
to it. Settings: `show` (which of `"steps"`, `"cost"` and `"time"`; leave cost out when
your `RunCosts` prices nothing), `from_share` (show it only once a limit is that share
used, 0.5 by default). With 0 it shows after every tool step, which small models read as a
shortage: on the business benchmark's largest lists one gave up after 3 model calls of a limit of 400 steps, "out
of budget", in 2 runs of 12, and in none of 12 with the default. A limit with no finite bound is left out. Callback: `before_model_callback`.
Returns nothing. See [runs](runs.md).

### `RunCosts(limits_key=None, pricing_key=None, cost_of_call=..., cost_of_tool=...)`

How `RunLimits` prices a run. `limits_key` and `pricing_key` are the state keys where a
turn's ceiling and its model's prices arrive. `cost_of_call(llm_response, pricing)` and
`cost_of_tool(tool_name, result)` return dollars; both default to 0, so with nothing set
only steps and time can pause a run.

### `SourcesPlugin(extractors)`

After each tool call, runs the product's extractors over the result, gives each source its
conversation-wide number, puts a `cite_sources` list at the start of the result and the records on
the call's event under `<namespace>_sources`, keyed by call id. On a final answer, puts the
numbers it cited and made up under `<namespace>_citations`. Callbacks:
`after_tool_callback` (in place), `on_event_callback`, `after_run_callback`,
`on_run_error_callback`. Returns nothing. See [sources](sources.md).

### `SteeringPlugin()`

Before each model call, writes the messages the person sent to the running turn into the
session and into this call's request. Callback: `before_model_callback`. Returns nothing.
See [runs](runs.md).

### `ToolLedgerPlugin()`

Records one ledger operation per tool call that runs, and a failed one when the tool raises.
Callbacks: `before_tool_callback`, `after_tool_callback`, `on_tool_error_callback`. Returns
nothing. See [ledger](ledger.md).

### `ToolResultLimitPlugin(max_chars, reader, compact=None)`

Shapes every tool result before the model sees it. First `compact(result)`, the product's own
pass, if given (it returns a smaller result or `None`). Then a result over `max_chars` (as
JSON) keeps its start and its end, with a note, and its whole text is saved as a conversation
file the note names when the run keeps files. The `reader` tool's own results are cut but
never saved again. A `max_chars` of 0 or less turns cutting off. Callback:
`after_tool_callback`. Returns a value: the compacted or cut result, which is why it goes last.
See [context](context.md).

### `TurnLogPlugin(model_name=...)`

One log line per tool call (`tool done: <name> <ms>ms`, or `tool failed: <name> <ms>ms
<ErrorType>` at error level) and per failed model call (`model call failed: <model>
<ErrorType>`). Names, durations and error types only: never arguments, results or the
provider's text. `model_name` rewrites the model id for the log. `open_calls()` says how many
tool calls are under way. Callbacks: `before_tool_callback`, `after_tool_callback`,
`on_tool_error_callback`, `on_model_error_callback`. Returns nothing.

### `TurnTimingPlugin(clock=time.perf_counter)`

One log line per turn: `setup_ms` (run start to first model request), `model_first_token_ms`
(that request to the first streamed text), `first_token_ms`, `total_ms`, the number of model
calls and the prompt and cached prompt tokens; then one line with each tool schema's size in
characters. Holds at most 256 turns in memory: when a new turn starts with 256 held (turns
cut off before their end), it clears them all. Callbacks: `before_run_callback`, `before_model_callback`,
`on_event_callback`, `after_run_callback`. Returns nothing.

### `UnavailableToolsPlugin(registry)`

Puts the names of the connected apps that couldn't be loaded for a turn on the next event,
under `<namespace>_unavailable_tools`, so a client can warn the person. `registry` is the
`UnavailableTools` the toolsets report to. Callbacks: `on_event_callback`,
`after_run_callback`. Returns nothing. See [tools](tools.md).

## What it costs

Most plugins add no model call, no network and no storage. The exceptions:

- `BadRepliesPlugin`: at most `asks` extra model calls per run for empty replies, as many for
  calls written as text, one for a dropped cut call, and two running for a call whose
  arguments aren't JSON.
- `RunLimits`: one last model call, capped at `last_call_tokens`, when a run reaches its
  ceiling and `last_call_tokens > 0`.
- `CheckpointPlugin`: on a heavy turn only, up to two advisor calls (plan and review) and
  one extra model step after a review; it reads the run's events at each tool call and
  each reply that ends the turn.
- `LoopGuardPlugin`: one extra model step when a note is sent; it reads the run's events at
  each reply and each tool call.
- `OldResultsPlugin`, `ToolResultLimitPlugin`: one conversation file saved per masked or cut
  result when the run keeps files ([context](context.md)).
- `McpAppPagesPlugin`: one page fetch per call with a page, on the tool's connection, held
  to `PageLimits` (8 seconds and 2,000,000 bytes by default), and the page kept with the
  conversation ([tools](tools.md)).
- `LedgerPlugin`, `ToolLedgerPlugin`: ledger writes ([ledger](ledger.md)).
- `ProgressReminderPlugin`: one short message in the request per silent stretch; it reads
  the request's messages at each model call.
- `SteeringPlugin`: one session event per message the person sent to the running turn.
- `RunMeterPlugin`: one line of about 30 to 50 tokens at the end of each request after a
  tool step, read at full price and never cached; nothing cached is lost (the benchmark:
  +0.3% billed input tokens, the same cache reads and breaks).
- In memory: `PrefixWatchPlugin` up to 512 sessions of digests, `TurnTimingPlugin` up to 256
  turns, `RunLimits`, `TurnLogPlugin` and `McpAppPagesPlugin` a small entry per open run or
  call, dropped when it ends. `BadRepliesPlugin` and `PlanFieldPlugin` keep one entry per
  agent of an open run, the model call it has going on, dropped when the run ends.
- On the wire: nothing. No plugin puts anything in session state before a model call, so a
  streamed reply's chunks are the size of what the model said (`tests/test_call_memory.py`
  compares them with plain ADK's). The one exception is the call at which `OldResultsPlugin`
  masks a batch, whose chunks carry the new mark and the names of the files it saved.

## Configure it

Every setting is a constructor argument, listed in each entry above. The settings objects
they take are `WindowSettings` and `MaskSettings` ([context](context.md)), `LoopSettings`
([runs](runs.md)), `ReminderSettings` (above), `PageLimits` ([tools](tools.md)), `RunCosts` (above) and the ledger's
start reader ([ledger](ledger.md)). The order snippet above shows a realistic set.

## Test code that uses it

- **ADK's in-memory runner and a scripted model.** Build the `App` with the plugins under
  test and run it with `InMemoryRunner`, with a `BaseLlm` subclass that yields chosen
  replies. `tests/test_prefix_watch.py` does this for `OldResultsPlugin` and
  `PrefixWatchPlugin`; `examples/test_assistant.py` runs `PlanFieldPlugin`,
  `BadRepliesPlugin`, `LoopGuardPlugin` and `TurnLogPlugin` in a whole app through the
  service.
- **Logs are the output** for `PrefixWatchPlugin`, `TurnLogPlugin` and `TurnTimingPlugin`:
  read them with pytest's `caplog` at `INFO`, as `tests/test_prefix_watch.py` does.
  `TurnTimingPlugin` takes a `clock`, so a test can step time by hand.
- **Plugins driven directly.** `tests/test_mcp_app_pages.py` builds `McpAppPagesPlugin` with
  `shows_pages=lambda server: True` (or `False`) and calls its callbacks against a local MCP
  server (`tests/mcp_app_server.py`).
- **Seams in the constructors.** `RunCosts` takes plain functions, so a test prices calls as
  it likes; `ContextBudgetPlugin` takes the window reader; `LedgerPlugin` reads nothing when
  no ledger writer is set; with no files rule set, no run keeps files and nothing is saved.

## Reference

| Name | One line |
| --- | --- |
| `ApprovalPlugin` | Asks the person before a tool with effects runs ([approval](approval.md)). |
| `BadRepliesPlugin` | Repairs arguments, holds a cut reply's calls, notes an empty reply ([replies](replies.md)). |
| `CacheUsagePlugin` | Copies the prompt-cache write count onto the response's metadata. |
| `CheckpointPlugin` | Consults the advisor at the plan and the review of a heavy turn ([tools](tools.md)). |
| `ContextBudgetPlugin` | Sets each run's compaction threshold from its model's window ([context](context.md)). |
| `HandBackPlugin` | Makes a call a background task handed back, so the person is asked about it ([runs](runs.md)). |
| `LedgerPlugin` | Records each model call of a run in the usage ledger ([ledger](ledger.md)). |
| `LoopGuardPlugin` | Notes repeated calls, then holds them for the person ([runs](runs.md)). |
| `LoopPausePlugin` | Ends the run paused after a repeated call nobody could be asked about. |
| `McpAppPagesPlugin` | Keeps the page an MCP server attaches to a call ([tools](tools.md)). |
| `OldResultsPlugin` | Sends older tool results as previews once the prompt nears its limit ([context](context.md)). |
| `PlanFieldPlugin` | Lets the agent's tool calls carry the plan ([tools](tools.md)). |
| `PrefixWatchPlugin` | Logs where each call's prompt first differs from the last one's. |
| `PromptPartsPlugin` | Puts what each call's prompt was made of on its ledger row. |
| `RunCosts` | How `RunLimits` prices calls and finds a turn's ceiling. |
| `RunLimits` | Pauses a run at its step, cost or time ceiling, after one last summing-up call. `standing(run_id, state)` returns what the run has used and its ceiling. |
| `RunMeterPlugin` | Shows the model what its run has used of its limits, past the cache point. |
| `SteeringPlugin` | Adds the person's mid-run messages before each model call ([runs](runs.md)). |
| `ToolLedgerPlugin` | Records each tool call that runs in the usage ledger ([ledger](ledger.md)). |
| `ToolResultLimitPlugin` | Compacts and cuts oversized tool results, keeping the whole as a file ([context](context.md)). |
| `TracePlugin` | Names each run for its trace ([traces.md](traces.md)). `create_service` adds it. |
| `TurnLogPlugin` | Logs tool calls and model failures by name, duration and error type. |
| `TurnTimingPlugin` | Logs where a turn's time to first token went. |
| `UnavailableToolsPlugin` | Tells the client which connected apps couldn't be loaded ([tools](tools.md)). |
