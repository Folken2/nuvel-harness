"""The business tasks with no model to pay: what each sends, and what a run survives.

    .venv/bin/python benchmarks/business/scripted.py            # both tables, about a minute
    .venv/bin/python benchmarks/check.py                        # the same against the baseline

The model is a plan (``plans.py``) behind a provider on this machine (``provider.py``), so
ADK, LiteLLM and the harness run whole and every figure is the same at every run. It can't
say how well a model judges: ``run.py`` asks real ones. It does say what they get to work with:

- whether the tools can give the right answer at all, by the scorer real models are held to;
- the prompt of each task, what of it a prompt cache bills, and the largest single prompt;
- how many of the records the answer rests on are still in the prompt when it is given. A model
  can't add up what it no longer sees, however good it is;
- which of a provider's faults (``faults.py``) a run gets over.

No request can leave this machine: the router's address is this script's own server, and its
key is replaced.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import multiprocessing
import os
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
# Before LiteLLM reads either. The address is set to this script's server once it is up.
os.environ["OPENROUTER_API_KEY"] = "scripted"
os.environ["OPENROUTER_API_BASE"] = "http://127.0.0.1:9"

import litellm  # noqa: E402

import apps  # noqa: E402
import arms  # noqa: E402
from company import company  # noqa: E402
from faults import CASES, Case  # noqa: E402
from figures import Figures, rendered  # noqa: E402
from plans import in_sight, querying, reading  # noqa: E402
from provider import Provider, Server  # noqa: E402
from run import one  # noqa: E402
from tasks import TASKS, Task  # noqa: E402

# Its name says which provider's cache points to send; no router has it.
MODEL = "openrouter/anthropic/claude-scripted"
SEED = 1
SCALES = (1, 4)
FAULT_ARMS = ("plain", "harness")
PARTS = (*(f"scale {scale}" for scale in SCALES), "faults")


class StrictTool(apps.AppTool):
    """Refuses an argument of another type than its schema's, as MCP servers do."""

    async def run_async(self, *, args: dict[str, Any], tool_context: Any) -> Any:
        kinds = {name: own.get("type") for name, own in self._schema["properties"].items()}
        wrong = [name for name, value in args.items() if kinds.get(name) == "integer" and not isinstance(value, int)]
        if wrong:
            return {"content": [{"type": "text", "text": json.dumps({"error": "invalid_type", "expected_integer": wrong})}], "isError": True}
        return await super().run_async(args=args, tool_context=tool_context)


async def _measured(server: Server, arm: str, task: Task, scale: int, case: Optional[Case] = None) -> dict[str, Any]:
    records = company(SEED, scale)
    plan = querying if arm == "tables" else reading
    provider = server.provider = Provider(plan(task, records), case.make() if case else None, own_names=bool(case and case.own_names))
    result = await one(MODEL, arm, task, SEED, scale, records)
    sent = provider.sent
    figures: dict[str, Any] = {"passed": result["passed"], "model_calls": sent.calls}
    if case is None:
        shown, needed = in_sight(task, records, sent.last_messages)
        figures |= {
            "prompt_tokens": sent.prompt, "billed_input_tokens": round(sent.billed), "largest_prompt": sent.largest,
            # Tables are queried, so nothing needs to be in sight.
            "records_out_of_sight": 0 if arm == "tables" else needed - shown,
        }
    return figures


async def _part(name: str) -> Figures:
    logging.disable(logging.CRITICAL)
    random.seed(SEED)
    litellm.suppress_debug_info = True
    apps.LATENCY_SECONDS = 0
    apps.AppTool = StrictTool  # type: ignore[misc]
    # The same retries, without the waits.
    arms.CLIENT = replace(arms.CLIENT, retry=replace(arms.CLIENT.retry, first_wait=0.01, max_wait=0.02))
    out: Figures = {}
    async with Server() as server:
        os.environ["OPENROUTER_API_BASE"] = server.url
        if name == "faults":
            for case in CASES:
                task = next(task for task in TASKS if task.id == case.task)
                for arm in FAULT_ARMS:
                    out[f"{case.name} | {arm}"] = await _measured(server, arm, task, 1, case)
            return out
        scale = int(name.split()[1])
        for task in TASKS:
            for arm in ("plain", "harness", "tables"):
                if arm in arms.ARMS:
                    out[f"{task.id}, scale {scale} | {arm}"] = await _measured(server, arm, task, scale)
    return out


def _run(name: str) -> Figures:
    return asyncio.run(_part(name))


def measure(parts: tuple[str, ...] = PARTS) -> Figures:
    """Every figure. Each part in a process of its own, side by side."""
    with ProcessPoolExecutor(len(parts), mp_context=multiprocessing.get_context("spawn")) as pool:
        return {key: own for part in pool.map(_run, parts) for key, own in part.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", nargs="+", choices=PARTS, default=list(PARTS))
    parser.add_argument("--json", type=Path)
    options = parser.parse_args()
    figures = measure(tuple(options.part))
    if options.json:
        options.json.write_text(json.dumps(figures, indent=1), encoding="utf-8")
    print(rendered(figures))


if __name__ == "__main__":
    main()
