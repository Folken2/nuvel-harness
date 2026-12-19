"""Whether the harness helps an agent do its job: tau-bench, with and without it.

Runs the same tau-bench tasks on the same model three ways and prints them side by side:

- ``reference``: tau-bench's own agent, a bare tool-calling loop. The figure to hold
  against the public leaderboard.
- ``plain``: an ADK agent with nothing around it.
- ``harness``: the same ADK agent with the harness around it.

``plain`` against ``reference`` says what ADK and this adapter cost or add; ``harness``
against ``plain`` is the harness's own effect. It calls a paid model for the agent, the
simulated person and the judge, so it is run by hand, never in the tests.

    export TAU2_DATA_DIR=/path/to/tau2-bench/data
    .venv/bin/python benchmarks/tau_bench/run.py --model openai/gpt-4.1-mini --num-tasks 5
    .venv/bin/python benchmarks/tau_bench/run.py --model openai/gpt-4.1 --domain retail --trials 4 --markdown

Setup, what the scores mean and what they don't: README.md beside this file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ARMS = ("reference", "plain", "harness")
LABELS = {"reference": "tau-bench's agent", "plain": "plain ADK", "harness": "with the harness"}

ROWS = (
    ("simulations", "Simulations"),
    ("passed", "Passed"),
    ("pass_rate", "Pass rate"),
    ("errors", "Ended in an error"),
    ("agent_messages", "Agent messages per simulation"),
    ("model_calls", "Model calls per simulation"),
    ("prompt_tokens", "Prompt tokens per simulation"),
    ("cached_tokens", "of which read from the prompt cache"),
    ("completion_tokens", "Completion tokens per simulation"),
    ("cost", "Agent cost per simulation, USD"),
)


def passed(reward: Optional[float]) -> bool:
    return reward is not None and abs(reward - 1.0) <= 1e-6


def summary(simulations: list[dict[str, Any]]) -> dict[str, Any]:
    """One arm's figures from its simulations, each a plain dict:
    ``reward``, ``termination``, and ``messages`` (the agent's, with ``usage`` and ``cost``).
    """
    count = len(simulations)
    figures: dict[str, Any] = {
        "simulations": count,
        "passed": sum(passed(simulation["reward"]) for simulation in simulations),
        "errors": sum(simulation["termination"] not in ("user_stop", "agent_stop") for simulation in simulations),
    }
    figures["pass_rate"] = figures["passed"] / count if count else 0.0
    totals = {"agent_messages": 0, "model_calls": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0}
    cost, priced = 0.0, False
    for simulation in simulations:
        for message in simulation["messages"]:
            usage = message.get("usage") or {}
            totals["agent_messages"] += 1
            # tau-bench's own agent makes one model call per message and doesn't count them.
            totals["model_calls"] += usage.get("model_calls", 1 if usage else 0)
            totals["prompt_tokens"] += usage.get("prompt_tokens", 0)
            totals["cached_tokens"] += usage.get("cached_tokens", 0)
            totals["completion_tokens"] += usage.get("completion_tokens", 0)
            if message.get("cost") is not None:
                cost, priced = cost + message["cost"], True
    for name, total in totals.items():
        figures[name] = total / count if count else 0.0
    figures["cost"] = cost / count if count and priced else None
    return figures


def _shown(name: str, value: Any) -> str:
    if value is None:
        return "n/a"
    if name == "pass_rate":
        return f"{value:.0%}"
    if name == "cost":
        return f"{value:.4f}"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return f"{value:,}"


def table(results: dict[str, dict[str, Any]], markdown: bool) -> str:
    arms = list(results)
    head = ["", *(LABELS[arm] for arm in arms)]
    body = [[label, *(_shown(name, results[arm][name]) for arm in arms)] for name, label in ROWS]
    if markdown:
        lines = ["| " + " | ".join(head) + " |", "| --- |" + " ---: |" * len(arms)]
        lines += ["| " + " | ".join(row) + " |" for row in body]
        return "\n".join(lines)
    widths = [max(len(row[column]) for row in [head, *body]) for column in range(len(head))]
    return "\n".join(
        "  ".join(cell.ljust(widths[0]) if column == 0 else cell.rjust(widths[column]) for column, cell in enumerate(row))
        for row in [head, *body]
    )


def _simulations(results: Any) -> list[dict[str, Any]]:
    """tau-bench's results as the plain dicts ``summary`` reads."""
    out = []
    for simulation in results.simulations:
        reason = simulation.termination_reason
        out.append(
            {
                "task": simulation.task_id,
                "trial": simulation.trial,
                "reward": simulation.reward_info.reward if simulation.reward_info else None,
                "termination": getattr(reason, "value", reason),
                "messages": [
                    {"usage": message.usage, "cost": message.cost}
                    for message in simulation.messages or []
                    # The opening greeting is tau-bench's, not a reply of the agent's.
                    if message.role == "assistant" and (message.usage or message.is_tool_call())
                ],
            }
        )
    return out


def _use_judge(model: str) -> Any:
    """Puts both of tau-bench's judges on ``model``. The scores are then this judge's,
    not the leaderboard's."""
    from tau2.data_model.semantic_communication import CommunicateScoring, SemanticCommunicateSettings
    from tau2.evaluator import evaluator_nl_assertions

    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS = model
    evaluator_nl_assertions.DEFAULT_LLM_NL_ASSERTIONS_ARGS = {}
    return CommunicateScoring(judge=SemanticCommunicateSettings(model=model, model_args={}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="the agent's model, as LiteLLM names it")
    parser.add_argument("--user-model", help="the simulated person's model (default: tau-bench's)")
    parser.add_argument("--judge-model", help="replace tau-bench's judge: scores no longer compare with the leaderboard")
    parser.add_argument("--domain", default="airline")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--num-tasks", type=int, help="the first N tasks (default: all)")
    parser.add_argument("--task-ids", nargs="+")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--name", default=time.strftime("%Y%m%d-%H%M%S"), help="names the saved results")
    parser.add_argument("--markdown", action="store_true", help="print the table as markdown")
    parser.add_argument("--json", type=Path, help="write every simulation's figures here")
    args = parser.parse_args()

    from tau2.data_model.simulation import TextRunConfig
    from tau2.runner import run_domain

    import agents

    agents.register()
    agent_names = {"reference": "llm_agent", "plain": agents.PLAIN, "harness": agents.HARNESS}
    shared: dict[str, Any] = {
        "domain": args.domain,
        "llm_agent": args.model,
        "llm_args_agent": {"temperature": args.temperature},
        "num_trials": args.trials,
        "num_tasks": args.num_tasks,
        "task_ids": args.task_ids,
        "max_concurrency": args.concurrency,
    }
    if args.user_model:
        shared["llm_user"] = args.user_model
        shared["llm_args_user"] = {"temperature": 0.0}
    if args.judge_model:
        shared["communicate_scoring"] = _use_judge(args.judge_model)

    results: dict[str, dict[str, Any]] = {}
    every: dict[str, list[dict[str, Any]]] = {}
    for arm in args.arms:
        print(f"\n=== {LABELS[arm]} ===", flush=True)
        config = TextRunConfig(agent=agent_names[arm], save_to=f"harness-{args.name}-{arm}", **shared)
        every[arm] = _simulations(run_domain(config))
        results[arm] = summary(every[arm])

    print(f"\n{args.domain}, {args.model}, {args.trials} trial(s)\n")
    print(table(results, args.markdown))
    if args.json:
        args.json.write_text(json.dumps({"summary": results, "simulations": every}, indent=2) + "\n")


if __name__ == "__main__":
    main()
