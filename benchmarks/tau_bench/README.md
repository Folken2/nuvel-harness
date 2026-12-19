# tau-bench: does the harness help an agent do its job?

`benchmarks/check.py` says what the harness costs on a scripted conversation. It can't say
whether an agent works as well with the harness around it: that takes a real model and
tasks with a right answer. [tau-bench](https://github.com/sierra-research/tau2-bench) has
them: a simulated person asks a customer-service agent for something, the agent talks to
them and calls tools under a written policy, and the task passes when the database ends up
as it should and the person was told what they had to be told.

`run.py` runs the same tasks on the same model three ways:

| Arm | What it is | What it tells you |
| --- | --- | --- |
| `reference` | tau-bench's own agent, a bare tool-calling loop | The figure to hold against the [leaderboard](https://taubench.com) |
| `plain` | An ADK `LlmAgent`, nothing around it | Against `reference`: what ADK and this adapter cost or add |
| `harness` | The same agent with the harness around it | Against `plain`: the harness's own effect |

All three get tau-bench's instruction and the domain's policy word for word.

It calls a paid model for the agent, the simulated person and the judge. It is run by
hand, never in the tests or in CI.

## Set up

tau-bench isn't on PyPI and its tasks are not in its wheel, so it is installed from a clone
kept outside this repository. It pins LiteLLM below the harness's floor, so it goes in
without its dependencies and runs on the harness's LiteLLM (checked with tau-bench 2.0.0 and
LiteLLM 1.114). `pip check` complains about that pin for as long as it is installed.

```bash
git clone --depth 1 --branch v2.0.0 https://github.com/sierra-research/tau2-bench ../tau2-bench
.venv/bin/pip install --no-deps -e ../tau2-bench
.venv/bin/pip install -r benchmarks/tau_bench/requirements.txt
export TAU2_DATA_DIR="$PWD/../tau2-bench/data"
```

Then the keys of the models you name, as LiteLLM reads them (`OPENAI_API_KEY`, ...).
tau-bench's simulated person and its judge are OpenAI models by default; with a key for
another provider or a router, name them yourself with `--user-model` and `--judge-model`.

## Run

```bash
# A smoke test: two tasks an arm, a few cents.
.venv/bin/python benchmarks/tau_bench/run.py --model openai/gpt-4.1-mini --num-tasks 2

# A reading worth comparing: every airline task, four trials an arm.
.venv/bin/python benchmarks/tau_bench/run.py --model openai/gpt-4.1 --trials 4 --markdown

# One arm, another domain, everything through one router key.
M=openrouter/openai/gpt-4.1-mini
.venv/bin/python benchmarks/tau_bench/run.py --model $M --user-model $M --judge-model $M \
  --domain retail --arms harness --json out.json
```

It prints tau-bench's own report for each arm, then one table: simulations, passes, runs
that ended in an error, and what a simulation used (agent messages, model calls, tokens,
cost). Each arm's conversations are saved under `$TAU2_DATA_DIR/simulations/harness-<name>-<arm>`;
`tau2 view` opens them.

## Reading the result

- **A few tasks say nothing.** A domain has 50 tasks and a pass is all or nothing: with one
  trial, two arms ten points apart are within noise. Use `--trials 4` or more, and compare
  arms run on the same day with the same models.
- **With `--judge-model` or `--user-model` the scores are yours.** They compare between
  arms of the same run, not with the leaderboard, which fixes both models.
- **Cost for the ADK arms is LiteLLM's list price** for the tokens the provider reported,
  the cached part at its cached price; `n/a` when LiteLLM has no price for the model yet.
  tau-bench prices its own agent from the provider's response. Compare tokens first.
- **A model call isn't an agent message.** A reply with two tool calls is one model call
  and reaches tau-bench as two messages, one call each.

## What the harness arm is

`assemblies.py` holds both agents. The harness arm has what acts on a conversation with
tools: the plan (`todo_list` and the plan field on the agent's tools), `ask_person`, the
repair of bad replies, the loop guard, the run's limits and meter, the progress reminder,
compaction and the prompt cache (ADK's own switch, turned on as a product would: it changes
what a call costs, never what is sent, and tau-bench's own agent reports no cached tokens). A question asked with `ask_person` reaches the simulated person as the
agent's message, with its options, and their next message is its answer.

Left out, because tau-bench gives them nothing to work on: approval (the benchmark's own
policy is what is tested, and nobody is there to answer the gate), the tool gateway (a dozen
tools of the agent's own, no connected servers), masking of old results and the result
limit (both need a tool that reads a saved copy), and routing, retry, the ledger, traces,
durable runs, steering and background tasks, which change how a run is operated and not
what the agent does. So this measures a part of the harness, and a tau-bench conversation
is short: it never reaches the sizes compaction is for.

## How it fits together

tau-bench asks an agent for one message at a time and runs every tool call itself, since
the calls are what it scores. ADK runs tools inside its loop. `conversation.py` keeps the
loop whole: a turn is one ADK run from the person's message to the agent's reply, as a
product runs it, and each tool call in it waits until tau-bench brings its result.
`agents.py` is the tau-bench agent class on top of that. `tests/test_tau_bench.py` drives
all of it with a scripted model; its last test runs only where tau-bench is installed.

Not supported: solo mode, voice, and tasks that start with tool calls already made (none
in the airline, retail or telecom domains).
