# Sources

An answer that rests on what a tool found can cite it: the model writes `[3]` after the
claim, and a client shows source 3 (its title, address, passage, a picture of it) beside
the answer. This package gives each source a number that stays the same for the whole
conversation, tells the model those numbers, sends the records to the client, and checks
which numbers an answer cited and which it made up. A product imports
`from harness.sources import ...` and `from harness.plugins import SourcesPlugin`.

The harness knows no tool's result format. The product writes one **extractor** per tool
that finds sources: a function from the call (`ToolCall(name, args, result)`) to the
`SourceDraft`s its result carries, or `[]` when the call isn't its tool's.

```python
from harness.plugins import SourcesPlugin
from harness.sources import CITE_INSTRUCTION, SourceDraft, ToolCall


def web_pages(call: ToolCall) -> list[SourceDraft]:
    if call.name != "search":
        return []
    return [SourceDraft(kind="web", title=hit["title"], url=hit["url"], snippet=hit.get("text"))
            for hit in call.result.get("hits", [])]


plugins = [..., SourcesPlugin([web_pages]), ..., tool_result_limit]
instruction = f"... {CITE_INSTRUCTION}"
```

## What it guarantees

- **A record is checked where it is made.** `SourceDraft(kind, title, url=, file_ref=,
  page=, snippet=, thumbnail_url=)` refuses an empty kind, a `url` or `thumbnail_url` that
  isn't http or https, and a page under 1. Whitespace in the title and snippet is collapsed;
  the title is cut to 300 characters and falls back to the url or the file, the snippet is
  cut to 1,000. `kind` is the product's own word (web, a knowledge base, a drive, an upload).
- **One number per source, all conversation long.** The plugin numbers sources from 1 in the
  order results come back, and keeps their keys in the session's state under
  `<namespace>_source_keys`, so a source found again, in this turn or a later one, after a
  restart or in a resumed session, gets its first number. Two drafts are the same source when
  their keys match (`source_key`): a web page by its address (scheme and host in lower case,
  no fragment, no trailing slash), a file by its `file_ref` and page, anything else by its
  kind and title. Parallel calls number on from each other's writes, and ADK saves the last
  write of the list when it merges their events.
- **The model reads the numbers first.** After a call, the result (a dict) gets a `cite` list
  at its start, `[{"n": 3, "title": "...", "page": 2}]`, in place. At the start, a cut of a
  long result keeps it (an MCP result keeps its other keys whole). A result that isn't a dict
  is left alone.
- **The client gets the records.** The call's event carries them under
  `<namespace>_sources`, keyed by call id: `{"call-1": [{"id": 3, "kind": "web", "title":
  "...", "url": "...", "snippet": "..."}]}`, id first, empty fields left out.
  `parse_source(record)` reads one back as a `Source`, or None when it isn't one.
- **The answer is checked, not changed.** On a final answer, `check_markers` reads its
  markers against the numbers the conversation has, and the event carries
  `<namespace>_citations`: `{"used": [1, 3], "invented": [9]}`, each number once, in the order
  first cited. The text has already streamed, so it stays as written; a client shows a chip
  only for a number it has a record of. An answer with no markers carries nothing.
- **A marker is `[n]` in prose.** `find_markers` reads `[1]` and `[1][3]`, and skips code
  (fenced and inline), a link's text (`[1](...)`), a reference definition (`[1]: ...` at a
  line's start) and an index like `a[1]`. `CITE_INSTRUCTION` teaches exactly that form.
- **A source never costs the call.** An extractor that raises is logged by the error's type
  and skipped; the others still run and the result goes to the model.

## What it costs

One pass of the product's extractors over each tool result, and a list of keys in the
session's state that grows by one per distinct source. A result with sources grows by its
`cite` list, about 15 tokens per source.

## How to test code that uses it

Test an extractor as a function on a recorded result. For the whole path, run the plugin in
an ADK `Runner` with a scripted model, as `tests/test_sources_run.py` does: the model's next
request shows the `cite` lists, and the events show the records and the check.
