# Business tasks, on real models

Can a small, cheap model do an office's list work as well as a large one, and what does the
harness change? Thirteen tasks over a made-up company's apps, each with one right answer: what
is overdue by region, which vendor bills to hold, what to reorder, who gets a reminder. The
script checks the final figures and every write exactly; no model judges another.

It is measured in two ways, the free one first.

## Scripted: no model to pay

```bash
.venv/bin/python benchmarks/business/scripted.py   # the tables below, about a minute
.venv/bin/python benchmarks/check.py               # the same against baseline.json; CI runs it
```

A plan stands in for the model (`plans.py`), behind a provider on this machine that speaks the
router's API (`provider.py`). ADK, LiteLLM and the harness run whole, over HTTP, and every
figure is the same at every run. No request can leave the machine: the script puts its own
address and a made-up key in place of the router's.

Two plans do each task. `reading` reads every page the task needs, as an agent with list tools
does. `querying` collects the same lists with `harness.tables` and answers with SQL, so its
answers show the tools give the right figures. All thirteen tasks together:

| Scale 4 | Plain ADK | Harness | Harness with tables |
| --- | ---: | ---: | ---: |
| Right answers | 13/13 | 13/13 | 13/13 |
| Records out of sight at the answer | 0 | 7,315 | 0 |
| Tasks answered that way | 0 | 7 | 0 |
| Model calls | 171 | 205 | 89 |
| Prompt tokens sent | 33,666,308 | 13,213,957 | 430,839 |
| Input tokens billed, with a prompt cache | 33,666,308 | 4,269,515 | 170,498 |
| Largest single prompt, in tokens | 621,277 | 165,369 | 18,058 |

*Records out of sight* is the line that says most about quality without a model. The harness
masks older results to keep a prompt small, so by the time a long list was read, most of it is
gone. The plan's arithmetic is taken as perfect, so it still answers right; a real model can't add
up what it no longer sees. That is where real models failed below. Plain ADK keeps it all, in
prompts no small model has room for, and is measured as it comes, with no prompt cache.

`faults.py` makes the provider fail on cue:

| What the provider does | Plain ADK | Harness |
| --- | --- | --- |
| a rate limit (429), once | fails | finishes |
| overloaded (503), twice or three times | fails | finishes |
| the prompt outgrows the model's window | fails | finishes |
| hangs up before the first word | fails | finishes |
| breaks off part-way, once or three times | fails | finishes |
| kept warm with no answer, once | fails | finishes |
| an empty reply, once or three times | fails | finishes |
| a call cut at the output limit | fails | finishes |
| a call's arguments aren't JSON, once | fails | finishes |
| the same, three times running | fails | **fails**, after asking twice |
| numbers sent as text | finishes | finishes |
| a call of an undeclared tool dropped, or passed on as text | finishes | finishes |
| the same, dropped after some words | finishes | **fails** |

Plain ADK declares every tool, so it has no undeclared one to call. A fault met with a real model
belongs in this file: it costs money to see once, and nothing to keep fixed.

What this can't say is how well a model judges: which rule applies, when to stop. That takes a
real one.

## On real models

It calls paid models, so it is run by hand, never in CI:

```bash
export OPENROUTER_API_KEY=...
.venv/bin/python benchmarks/business/run.py --model openrouter/anthropic/claude-haiku-5.5 \
    --arms harness tables --set dev --trials 3 --budget 1 --json out.json
```

`--budget` is a stop, in USD: no task starts once it is spent (those under way finish).

| Arm | What it is |
| --- | --- |
| `plain` | ADK as it comes, every tool declared |
| `cached` | the same with ADK's prompt cache on; used for the large models |
| `harness` | the harness as [docs/plugins.md](../../docs/plugins.md) assembles it |
| `tables` | the same with [`harness.tables`](../../docs/tables.md) |

The apps answer as MCP servers do: pages of 25 to 50, three ways of paging, 150 ms a call, and
tools nobody needs beside the ones that matter. Each trial has another seed's company.
`--scale 4` has four times the invoices, tickets and orders.

### Results

December 2026. "Before" is the harness as it was; "now" has the tables, the later run meter and
the recovery of lost calls.

**Held-out tasks**: six tasks over other apps than those used while building, on seeds no change
was made on (4 to 8), thirty runs in a column.

| | Haiku 5.5, before | Haiku 5.5, now | DeepSeek V4.1 Flash, before | DeepSeek V4.1 Flash, now |
| --- | ---: | ---: | ---: | ---: |
| Tasks passed | 23/30 | 30/30 | 29/30 | 30/30 |
| Time to first token, s, median / p95 | 1.3 / 22.7 | 0.9 / 2.3 | 0.4 / 1.1 | 0.4 / 1.0 |
| Whole task, s, median / p95 | 29.1 / 77.1 | 14.7 / 25.7 | 52.0 / 125.0 | 25.0 / 48.3 |
| Model calls per task | 5.8 | 7.3 | 12.6 | 15.1 |
| Prompt tokens per task | 110,413 | 93,068 | 312,399 | 136,237 |
| Largest prompt, median | 27,342 | 18,212 | 34,943 | 13,276 |
| Prompt read from the cache | 74% | 85% | 84% | 89% |
| Output tokens per task | 8,869 | 2,775 | 16,475 | 5,005 |
| Cost per task, USD | 0.0089 | 0.0039 | 0.0106 | 0.0031 |

**Four times the records** (`--set dev --scale 4`, fourteen runs in a column):

| | Haiku 5.5, before | Haiku 5.5, now | DeepSeek V4.1 Flash, before | DeepSeek V4.1 Flash, now |
| --- | ---: | ---: | ---: | ---: |
| Tasks passed | 7/14 | 13/14 | 11/14 | 13/14 |
| Time to first token, s, median / p95 | 2.2 / 25.8 | 1.1 / 3.8 | 0.6 / 2.5 | 0.4 / 1.1 |
| Whole task, s, median / p95 | 76.2 / 426.9 | 23.3 / 58.7 | 69.4 / 600.0 | 39.5 / 79.8 |
| Prompt tokens per task | 1,258,426 | 75,608 | 1,893,411 | 162,328 |
| Largest prompt, median | 145,194 | 12,258 | 64,038 | 14,116 |
| Prompt read from the cache | 74% | 87% | 85% | 91% |
| Cost per task, USD | 0.2360 | 0.0043 | 0.0419 | 0.0031 |

**Development tasks, scale 1**: seven tasks, three trials. Tasks passed hardly moved, the cost
and the time did.

| | Plain ADK | Harness, before | Harness, now |
| --- | ---: | ---: | ---: |
| Haiku 5.5: passed | 19/21 | 18/21 | 17/21 (19 and 20 in two earlier runs) |
| Haiku 5.5: USD per task | 0.0890 | 0.0181 | about 0.004 |
| DeepSeek V4.1 Flash: passed | 21/21 | 20/21 | 19/19 (the last run was stopped early) |
| DeepSeek V4.1 Flash: USD per task | 0.0178 | 0.0123 | about 0.003 |

**Large models**, on plain ADK with its cache on, one trial of each task at scale 1:

| | Opus 5.6 | GPT-6.2 Sol |
| --- | ---: | ---: |
| Development tasks | 7/7, 0.342 USD a task | 7/7, 0.089 USD a task |
| Held-out tasks (seed 1) | 6/6, 0.316 USD a task | 5/6, 0.088 USD a task |
| Whole task, s, median (held-out) | 20.8 | 22.8 |

### Read them with care

- **The samples are small.** Haiku's gain in tasks passed on the held-out set and at scale 4 is
  large enough to believe. DeepSeek's (29 to 30, 11 to 13) is not, and nor is any difference of a
  task or two. The differences in tokens, time and cost are large in every set.
- **The large models had one trial each**, on other seeds, and in ADK, not in their makers' own
  apps, which have code tools of their own.
- **These are list tasks.** They say nothing about writing, long documents or judgement.
- The held-out tasks ran once before on seeds 1 to 3, where they showed two faults: lost calls
  behind the tool gateway, and a scorer that refused `"billed (EUR)"` for `"billed"`. Both were
  fixed, and the large models' replies scored again; the figures above are from later runs.
- `sla-credits` on seed 1 has a ticket opened exactly 90 days ago, which "in the last 90 days"
  can be read either way. It is scored one way, and cost Haiku one run.

### What still fails

- **Rules read too widely.** `top-debtors` asks what accounts owe; the policy leaves disputed
  invoices out of reminders, and Haiku leaves them out of the debt too, in about half its runs.
  The large models don't. The query is right for the wrong question, so no tool fixes it.
- **A lost call after a sentence.** When a provider drops a call but passes on the words before it
  ("Now let me search the wiki"), the reply looks like an answer and the turn ends. It cost
  DeepSeek its one failure at scale 4.
