"""Business tasks with one right answer, on a real model, with and without the harness.

    export OPENROUTER_API_KEY=...
    .venv/bin/python benchmarks/business/run.py --model openrouter/anthropic/claude-haiku-5.5 --arms plain harness \
        --set dev --trials 3 --budget 1 --json out.json

It calls paid models, so it is run by hand, never in the tests. README.md says how to read it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

from google.adk.agents.run_config import RunConfig, StreamingMode  # noqa: E402
from google.adk.runners import InMemoryRunner  # noqa: E402
from google.genai import types  # noqa: E402

from apps import app_tools  # noqa: E402
from arms import ARMS, MAX_STEPS, Wire  # noqa: E402
from company import Company, company  # noqa: E402
from tasks import TASKS, Task, score  # noqa: E402

GIVE_UP_SECONDS = 600


async def one(model: str, arm: str, task: Task, seed: int, scale: int = 1, records: Optional[Company] = None) -> dict[str, Any]:
    """One task on one arm: the figures of its conversation, and whether it was passed.
    ``records`` is the company to work on, where the caller made it."""
    records, wire = records or company(seed, scale), Wire()
    app = ARMS[arm](model, wire, app_tools(records))
    runner = InMemoryRunner(app=app)
    session = await runner.session_service.create_session(app_name=app.name, user_id="person")
    started, first_words, reply, error, tools = time.perf_counter(), None, "", "", []

    async def talk() -> None:
        nonlocal first_words, reply, error
        async for event in runner.run_async(
            user_id="person", session_id=session.id,
            new_message=types.Content(role="user", parts=[types.Part(text=task.ask)]),
            run_config=RunConfig(streaming_mode=StreamingMode.SSE, max_llm_calls=MAX_STEPS),
        ):
            parts = event.content.parts if event.content and event.content.parts else []
            words = "".join(part.text for part in parts if part.text and not part.thought)
            if words and first_words is None:
                first_words = time.perf_counter() - started
            if not event.partial:
                tools.extend(part.function_call.name for part in parts if part.function_call)
                if words and event.author != "user":
                    reply = words
            if event.error_code:
                error = str(event.error_code)

    try:
        await asyncio.wait_for(talk(), GIVE_UP_SECONDS)
    except Exception as raised:  # noqa: BLE001 - a conversation that broke is a task not passed
        error = f"{type(raised).__name__}: {str(raised)[:200]}"
    seconds = time.perf_counter() - started
    passed, why = score(task, records, reply)
    calls = wire.calls
    await runner.close()
    return {
        "model": model, "arm": arm, "task": task.id, "held_out": task.held_out, "seed": seed, "scale": scale, "passed": passed and not error,
        "why": why, "error": error, "seconds": seconds, "first_words": first_words, "model_calls": len(calls), "tool_calls": len(tools),
        "ttft": [call.first_chunk for call in calls if call.first_chunk is not None],
        "call_seconds": [call.seconds for call in calls],
        "prompt": sum(call.prompt for call in calls), "cached": sum(call.cached for call in calls),
        "cached_after_first": sum(call.cached for call in calls[1:]), "prompt_after_first": sum(call.prompt for call in calls[1:]),
        "largest_prompt": max((call.prompt for call in calls), default=0), "first_prompt": calls[0].prompt if calls else 0,
        "output": sum(call.output for call in calls), "cost": sum(call.cost for call in calls),
        "providers": sorted({call.provider for call in calls if call.provider}), "tools": tools, "reply": reply[-1500:],
    }


def _middle(values: list[float]) -> float:
    return statistics.median(values) if values else 0.0


def _high(values: list[float]) -> float:
    return sorted(values)[min(len(values) - 1, int(len(values) * 0.95))] if values else 0.0


def summary(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One arm's figures over its conversations."""
    count = len(runs)
    first = [time for run in runs for time in run["ttft"]]
    prompt = sum(run["prompt"] for run in runs)
    after = sum(run["prompt_after_first"] for run in runs)
    cost, passed = sum(run["cost"] for run in runs), sum(run["passed"] for run in runs)
    return {
        "Tasks passed": f"{passed}/{count} ({passed / count:.0%})",
        "Ended in an error": sum(bool(run["error"]) for run in runs),
        "TTFT of a model call, s (median)": _middle(first),
        "TTFT of a model call, s (p95)": _high(first),
        "Whole task, s (median)": _middle([run["seconds"] for run in runs]),
        "Whole task, s (p95)": _high([run["seconds"] for run in runs]),
        "Model calls per task": sum(run["model_calls"] for run in runs) / count,
        "Tool calls per task": sum(run["tool_calls"] for run in runs) / count,
        "Prompt tokens per task": round(prompt / count),
        "Read from the cache": f"{sum(run['cached'] for run in runs) / prompt:.0%}" if prompt else "n/a",
        "Read from the cache, after the first call": f"{sum(run['cached_after_first'] for run in runs) / after:.0%}" if after else "n/a",
        "First prompt, tokens (median)": round(_middle([run["first_prompt"] for run in runs])),
        "Largest prompt, tokens (median)": round(_middle([run["largest_prompt"] for run in runs])),
        "Largest prompt, tokens (max)": max(run["largest_prompt"] for run in runs),
        "Output tokens per task": round(sum(run["output"] for run in runs) / count),
        "Cost per task, USD": f"{cost / count:.4f}",
        "Cost per passed task, USD": f"{cost / passed:.4f}" if passed else "n/a",
    }


def table(runs: list[dict[str, Any]]) -> str:
    columns: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        columns.setdefault((run["model"].split("/")[-1], run["arm"]), []).append(run)
    figures = {key: summary(own) for key, own in columns.items()}

    def shown(value: Any) -> str:
        return f"{value:,.1f}" if isinstance(value, float) else f"{value:,}" if isinstance(value, int) else value

    lines = ["| | " + " | ".join(f"{model}, {arm}" for model, arm in figures) + " |", "| --- |" + " ---: |" * len(figures)]
    lines += [f"| {row} | " + " | ".join(shown(own[row]) for own in figures.values()) + " |" for row in next(iter(figures.values()))]
    lines += ["", "| Task | " + " | ".join(f"{model}, {arm}" for model, arm in figures) + " |", "| --- |" + " ---: |" * len(figures)]
    for task in dict.fromkeys(run["task"] for run in runs):
        cells = []
        for own in columns.values():
            tried = [run for run in own if run["task"] == task]
            cells.append(f"{sum(run['passed'] for run in tried)}/{len(tried)}, {_middle([run['seconds'] for run in tried]):.0f} s")
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


async def _all(options: argparse.Namespace) -> list[dict[str, Any]]:
    chosen = [task for task in TASKS if options.set == "all" or task.held_out == (options.set == "held-out")]
    if options.only:
        chosen = [task for task in chosen if task.id in options.only]
    # Turn about, so a slow minute of a provider's falls on every arm.
    work = [(arm, task, seed) for seed in range(options.seed, options.seed + options.trials) for task in chosen for arm in options.arms]
    turns, done, spent = asyncio.Semaphore(options.concurrency), [], 0.0

    async def run(arm: str, task: Task, seed: int) -> None:
        nonlocal spent
        async with turns:
            if spent >= options.budget:
                print(f"not run, the budget is spent: {arm} {task.id} seed {seed}", file=sys.stderr)
                return
            result = await one(options.model, arm, task, seed, options.scale)
            spent += result["cost"]
            done.append(result)
            print(f"{'pass' if result['passed'] else 'FAIL'} {arm:8} {task.id:20} seed {seed} {result['seconds']:5.0f}s calls {result['model_calls']:3} "
                  f"tools {result['tool_calls']:3} prompt {result['prompt']:9,} ${result['cost']:.4f} {result['error'] or result['why']}"[:260], file=sys.stderr)

    await asyncio.gather(*(run(*item) for item in work))
    order = {item: index for index, item in enumerate((arm, task.id, seed) for arm, task, seed in work)}
    return sorted(done, key=lambda run: (options.arms.index(run["arm"]), order[run["arm"], run["task"], run["seed"]]))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="as LiteLLM names it")
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=["plain", "harness"])
    parser.add_argument("--set", choices=("dev", "held-out", "all"), default="dev")
    parser.add_argument("--only", nargs="+", help="these tasks of the set")
    parser.add_argument("--trials", type=int, default=3, help="each on another seed's company")
    parser.add_argument("--seed", type=int, default=1, help="the first trial's seed")
    parser.add_argument("--scale", type=int, default=1, help="times the records: 1 is about 400 invoices, 4 about 1,600")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--budget", type=float, required=True, help="USD: no task starts once this is spent")
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    logging.disable(logging.WARNING)
    runs = asyncio.run(_all(options))
    if options.json:
        options.json.write_text(json.dumps(runs, indent=1))
    print(table(runs))
    print(f"\nSpent: ${sum(run['cost'] for run in runs):.4f}")


if __name__ == "__main__":
    main()
