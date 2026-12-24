"""The scripted business tasks' figures: what moved between two measurements, and the tables."""

from __future__ import annotations

from typing import Any

# (task or fault, scale | arm) -> its figures
Figures = dict[str, dict[str, Any]]


def differences(before: Figures, now: Figures, margin: float, recorded: bool) -> list[str]:
    """What moved on the business tasks, a line each. A recorded baseline is out of date
    whichever way a figure moved; against another commit only what got worse counts."""
    found = []
    for key, own in now.items():
        was = before.get(key)
        if was is None:
            if recorded:
                found.append(f"{key}: not in the baseline")
            continue
        if not recorded and own["passed"] and not was["passed"]:
            continue  # It stopped early before and finishes now: its extra calls are the work done.
        for figure, value in own.items():
            old = was.get(figure)
            if figure == "passed":
                worse, moved = bool(old) and not value, old != value
            elif old is None:
                worse = moved = recorded
            else:
                share = 0.0 if figure in ("model_calls", "records_out_of_sight") else margin
                worse, moved = value > old * (1 + share), abs(value - old) > old * share
            if worse or (recorded and moved):
                found.append(f"{key}: {figure} was {old}, is {value}")
    if recorded:
        found += [f"{key}: in the baseline, not measured now" for key in before if key not in now]
    return found


def rendered(figures: Figures) -> str:
    """The business tasks' figures as Markdown: added up at each scale, then the faults."""
    tables: dict[str, dict[str, list[dict[str, Any]]]] = {}
    faults: dict[str, dict[str, dict[str, Any]]] = {}
    for key, own in figures.items():
        name, arm = key.rsplit(" | ", 1)
        if "prompt_tokens" in own:
            tables.setdefault(name.rsplit(", ", 1)[1], {}).setdefault(arm, []).append(own)
        else:
            faults.setdefault(name, {})[arm] = own
    lines: list[str] = []
    for scale, arms in tables.items():
        lines += [f"| Business tasks, {scale} | " + " | ".join(arms) + " |", "| --- |" + " ---: |" * len(arms)]
        rows = {
            "Right answers": lambda own: f"{sum(run['passed'] for run in own)}/{len(own)}",
            "Records out of sight at the answer": lambda own: f"{sum(run['records_out_of_sight'] for run in own):,}",
            "Tasks answered that way": lambda own: str(sum(run["records_out_of_sight"] > 0 for run in own)),
            "Model calls": lambda own: f"{sum(run['model_calls'] for run in own):,}",
            "Prompt tokens sent": lambda own: f"{sum(run['prompt_tokens'] for run in own):,}",
            "Input tokens billed, with a prompt cache": lambda own: f"{sum(run['billed_input_tokens'] for run in own):,}",
            "Largest single prompt, in tokens": lambda own: f"{max(run['largest_prompt'] for run in own):,}",
        }
        lines += [f"| {label} | " + " | ".join(show(own) for own in arms.values()) + " |" for label, show in rows.items()] + [""]
    if faults:
        arms_of = list(next(iter(faults.values())))
        lines += ["| What the provider does | " + " | ".join(arms_of) + " |", "| --- |" + " --- |" * len(arms_of)]
        for name, own in faults.items():
            cells = [f"{'finishes' if own[arm]['passed'] else '**fails**'}, {own[arm]['model_calls']} calls" for arm in arms_of]
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines).strip()
