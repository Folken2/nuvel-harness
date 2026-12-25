# Tables

"How much is overdue, by region?" makes a model read a list page by page and add it up in its
head. Every page stays in the prompt for the rest of the conversation, so each later step costs
more and takes longer, and the adding up is where models slip, small ones first. Masking and
compaction ([context.md](context.md)) deal with rows that are already in the prompt. With this
package they never get there.

`TableToolset` gives the agent two tools:

- `collect_records(tool, table, arguments, for_each)` calls one of the agent's own list tools
  through all its pages and keeps the records as a table. The model gets the table's columns,
  its size and whether the list is whole, never the records.
- `query_records(sql)` runs one SELECT over the conversation's tables and answers with the rows.

On the business benchmark ([../benchmarks/business/README.md](../benchmarks/business/README.md))
that is what lets a small model do a long list as well as a large one, at a fraction of the
prompt.

## What it guarantees

- **Nothing is collected without the product's yes.** `may_collect(tool, arguments)` is asked
  about every call before any is made. See the next section: it matters.
- **A list that may be cut short is never called whole.** The answer has `whole_list`, and
  `not_whole_because` when it is false: a limit was reached, the tool gave the same page twice,
  it counts more records than it gave, it says there are more and takes no argument for them, or
  it gave as many as a page holds and doesn't say whether that is all.
- **Any server's paging, without a rule per server.** A next-page token, a page number (from 0
  or 1), an offset and the last record's id are read from the answer and from the tool's own parameters, by the names
  in common use. When the answer gives a total, the pages left are read side by side.
- **A spreadsheet's rows are records too.** An answer that is rows of cells is read as a table
  under its header row, below any title, and each record keeps its row number (`sheet_row`).
  Which row is the header is read from the cells and can be wrong, so the answer's `check` says
  which one was taken and shows the last record, which is often a total to leave out. A range
  that ends at a row and is full (`A1:F100`) isn't called whole; `A:F` is. Amounts sent as
  formatted text ("$1,200") stay text: have the source tool ask for unformatted values.
- **A query can only read.** SQLite's authorizer refuses everything but SELECT and plain
  functions, on a database that is in memory and has no other attached; a query has a time
  limit and an answer has a size limit, and a cut answer says so.
- **Tables belong to one conversation**, by app, person and session id.
- **They outlive the process where the conversation keeps files.** Each table is then saved as
  a conversation file too and read back when needed. A conversation that keeps none loses its
  tables with the process, and the model is told to collect again.

## What a collection goes past

`collect_records` calls the source tool itself, so **those calls don't pass the app's plugins**:
no approval, no ledger row for each page, no loop guard, no result limit. The call of
`collect_records` passes them, as any tool call does. So:

- Let `may_collect` say yes only to calls that change nothing and that your policy would run
  unasked. Ask the same policy your approval gate asks. A server's own "read only" hint is the
  server's word, not yours.
- `query_records` hands the model text the source wrote. If your gate asks before some calls
  once outside content was read, count both of these tools as outside content.
- If you bill or limit calls per tool, count them in `may_collect` or in the tool.

## What it costs

- **Two declarations**, 700 to 950 tokens in every prompt by the tokenizer, cached like the rest. On a
  conversation that never reads a long list that is all it does.
- **Memory.** The latest 64 conversations' tables, up to 200,000 records each. Set
  `TableSettings.conversations` and `max_records` for your process.
- **Calls to the source.** Up to 200 calls, 50,000 records or 90 seconds a collection, six calls
  at once (`CollectLimits`). A source with a strict rate limit wants a lower `at_once`.

## Configure

```python
from harness.tables import CollectLimits, TableSettings, TableToolset

tables = TableToolset(
    [crm, billing],                              # the agent's own toolsets, unwrapped
    may_collect=lambda tool, arguments: policy.runs_unasked(tool, arguments),
    settings=TableSettings(collect=CollectLimits(at_once=4)),
)
agent = LlmAgent(..., tools=[tables, gateway.defer(crm), gateway.defer(billing), gateway.toolset])
```

Give it the toolsets themselves, not what `gateway.defer` returns: a list can then be collected
without loading its tool first.

**Tools no toolset lists.** Some servers run hundreds of tools through one, a router that takes the
real tool's name and arguments inside its own. Nothing lists those tools, so pass `find_tool`: given
the name the model asked for and the call's context, it answers with a `BaseTool` that declares
that tool's own parameters and calls it, or None. It is asked only for a name the sources don't
have, and `may_collect` is asked about what it returns. Have it find only what this person may
reach on this run.

**Erasing a conversation.** Pass `tables.forget` to `add_erasure_routes(..., forget=[tables.forget])`.
It drops what this process holds for the conversation and its background tasks, or for all of a
person's; the saved copies are conversation files and go with those.

| Name | What it is |
| --- | --- |
| `TableToolset(sources, may_collect, settings, find_tool)` | The toolset with both tools; `forget` drops what it holds. |
| `MayCollect` | `(tool, arguments) -> bool`: whether this call may be made unasked. |
| `FindTool` | `(name, context) -> BaseTool or None`, awaited: a tool the sources don't list. |
| `TableSettings` | Limits on a query's answer and time, on conversations and records kept; `collect`. |
| `CollectLimits` | `max_calls`, `max_rows`, `max_seconds` and `at_once` for one collection. |

## Test code that uses it

`tests/test_tables.py` drives both tools with stand-in list tools, one for each way of paging,
through ADK's own runner contexts. Test your `may_collect` on every tool that writes: the
toolset asks it, and has no other way to know.
