# Sources

An answer that rests on what a tool found can cite it: the model writes `[3]` after the
claim, and a client shows source 3 (its title, address, passage, a picture of it) beside
the answer. This package gives each source a number that stays the same for the whole
conversation, tells the model those numbers, sends the records to the client, and checks
which numbers an answer cited and which it made up. A product imports
`from harness.sources import ...` and `from harness.plugins import SourcesPlugin`.

The harness knows no tool's result format. The product writes one **extractor** per tool
that finds sources: a function from the call (`ToolCall(name, args, result)`) to the
`SourceDraft`s its result carries, or `[]` (or None) when the call isn't its tool's. A
draft with a bad address raises where it is made, so an extractor that reads many hits
makes each draft in its own `try` to keep the others.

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

A file the person sends with a message can be cited too. A **message extractor** reads the
message (`types.Content`) and returns the drafts of the files in it; the plugin takes a
list of them as its second argument:

```python
def uploads(message: types.Content) -> list[SourceDraft]:
    return [SourceDraft(kind="upload", title=part.inline_data.display_name,
                        file_ref=part.inline_data.display_name)
            for part in message.parts or []
            if part.inline_data and part.inline_data.display_name]


SourcesPlugin([web_pages], [uploads])
```

## What it guarantees

- **A record is checked where it is made.** `SourceDraft(kind, title, url=, file_ref=,
  page=, snippet=, thumbnail_url=)` refuses an empty kind, a `url` or `thumbnail_url` that
  isn't http or https, and a page under 1. Whitespace in the title and snippet is collapsed;
  the title falls back to the url or the file and is cut to 300 characters, the snippet is
  cut to 1,000. A page is a whole number. `kind` is the product's own word (web, a knowledge base, a drive, an upload).
- **One number per source, all conversation long.** The plugin numbers sources from 1 in the
  order results come back, and keeps their keys in the session's state under
  `<namespace>:source_keys` (a name with a colon, which ADK's state schema check leaves to
  its owner), so a source found again, in this turn or a later one, after a restart or in a
  resumed session, gets its first number. Two drafts are the same source when their keys
  match: a file by its `file_ref` and page; a web page by its address (scheme and host in
  lower case, no default port, query parameters in order, no fragment, no trailing slash)
  and page; anything else by its kind and title, so an extractor gives a url or a file
  whenever it has one. Parallel calls number on from each other's writes, and ADK saves the last
  write of the list when it merges their events.
- **The model reads the numbers first.** After a call, the result (a dict) gets a
  `cite_sources` list (`CITE_KEY`) at its start, `[{"n": 3, "title": "...", "page": 2}]`, in
  place. At the start, a cut of a long result keeps it (an MCP result keeps its other keys
  whole). A result that isn't a dict is left alone, and so is one that already has a key of
  that name: its sources still go to the client, but the model isn't told their numbers.
- **A message's files are numbered before the run starts.** The message gets one more text
  part at its end, in place: `cite_sources: [{"n": 1, "title": "plan.pdf"}]`. That is the
  message the session saves, so a later turn reads the same numbers. The records go on the
  run's first event under `<namespace>_message_sources`, a list (`[{"id": 1, "kind":
  "upload", "title": "plan.pdf", "file_ref": "plan.pdf"}]`), and that event's state delta
  saves the new keys. ADK appends an event before the run goes on, so a tool's sources number
  on after the message's. A file sent again keeps its number. A message extractor that
  raises is logged by the error's type and skipped, like a tool's.
- **The client gets the records.** The call's event carries them under
  `<namespace>_sources`, keyed by call id: `{"call-1": [{"id": 3, "kind": "web", "title":
  "...", "url": "...", "snippet": "..."}]}`, id first, empty fields left out.
  `parse_source(record)` reads one back as a `Source`, or None when it isn't one.
- **The answer is checked, not changed.** On a final answer, `check_markers` reads its
  markers against the numbers the conversation has, and the event carries
  `<namespace>_citations`: `{"used": [1, 3], "invented": [9]}`, each number once, in the order
  first cited. The text has already streamed, so it stays as written; a client shows a chip
  only for a number it has a record of. An answer with no markers carries nothing.
- **A marker is `[n]` in prose, with a page if it has one.** `[2 p.14]` (or `[2 p. 14]`)
  cites page 14 of source 2; the page is the client's to read, and the check counts the
  number only. `find_markers` reads `[1]` and `[1][3]` wherever they
  stand: after a space, a word or a figure (`wet[1]`, `2024[1]`), or in a language written
  without spaces. It skips code (fenced, a fence never closed running to the end, and inline
  spans, which never cross a blank line), a link's text (`[1](...)`), a reference link's
  label (`[docs][1]`) and a reference definition (`[1]: ...` at a line's start). It reads the
  text once, in time linear in its length. `CITE_INSTRUCTION` teaches that form.
- **A source never costs the call.** An extractor that raises is logged by the error's type
  and skipped; the others still run and the result goes to the model.

- **Sub-agents.** A sub-agent run as a tool numbers its sources in the same state, but
  its events don't reach the client: a product that shows citations from a sub-agent's
  findings passes the records up itself.

## What it costs

One pass of the product's extractors over each tool result and each message, and a list of
keys in the session's state that grows by one per distinct source. A message with files
grows by its `cite_sources` line. A result with sources grows by its
`cite_sources` list: a number and a title per source, up to about 80 tokens for a
300-character title.

## How to test code that uses it

Test an extractor as a function on a recorded result. For the whole path, run the plugin in
an ADK `Runner` with a scripted model, as `tests/test_sources_run.py` does: the model's next
request shows the `cite_sources` lists, and the events show the records and the check.
