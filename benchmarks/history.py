"""How a long turn's cost moved over the last merges: the benchmark, commit by commit.

Run from the repository root:

    .venv/bin/python benchmarks/history.py                       # the last 10 merges, as a table
    .venv/bin/python benchmarks/history.py --last 20 --html out.html
    .venv/bin/python benchmarks/history.py --json out.json --markdown

It takes the last commits on the branch's first-parent line (one per merged pull request),
unpacks each one's package and runs ``long_turn.py`` on it, the way ``check.py --against``
does for one commit. Every commit is measured here, in this run, with this checkout's
script: so the times compare with each other as well as the sizes, which a file of figures
gathered on different machines could not offer. Nothing is kept between runs.

The commits are measured turn about, ``--rounds`` times, and the fastest of each time
counts, so that none has the machine at a quieter moment than the others.

A commit this checkout's benchmark can't run on (it imports a name the commit doesn't have
yet) is left out and named: the history starts where the benchmark does.

Exit status: 0 with a history, 2 when no commit could be measured.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import check  # noqa: E402  (a script beside this one, not a package)

PAGE = HERE / "history.html"
# What the page and the table show, in this order: one chart each, never two on one axis.
SHOWN = ("billed_input_tokens", "prompt_tokens", "largest_prompt", "loop_ms_per_step", "harness_ms_per_step", "stream_bytes_per_chunk")
# The times are the same run for every assembly: one line says it.
ONCE = ("loop_ms_per_step", "harness_ms_per_step", "stream_bytes_per_chunk")
FIRST = "with the harness"


@dataclass(frozen=True)
class Commit:
    """One commit of the line, as the history names it."""

    sha: str
    date: str
    title: str


@dataclass(frozen=True)
class Point:
    """One commit and what the benchmark measured of it."""

    commit: Commit
    figures: check.Figures


def parsed(log: str) -> list[Commit]:
    """The commits in ``git log --format=%H%x1f%ad%x1f%s%x1f%b%x1e`` output, oldest first.

    A merge commit's subject says only which branch came in: its title is the pull
    request's, the first line of its body, with the number from the subject.
    """
    commits: list[Commit] = []
    for record in log.split("\x1e"):
        fields = record.strip("\n").split("\x1f")
        if len(fields) < 4 or not fields[0]:
            continue
        sha, date, subject, body = fields[0], fields[1], fields[2], fields[3]
        title = subject
        if subject.startswith("Merge pull request #"):
            number = subject.split()[3]
            first = next((line.strip() for line in body.splitlines() if line.strip()), "")
            title = f"{first} ({number})" if first else subject
        commits.append(Commit(sha, date, title))
    return commits[::-1]


def line(branch: str, last: int) -> list[Commit]:
    """The last ``last`` commits on ``branch``'s first-parent line, oldest first."""
    log = subprocess.run(
        ["git", "log", "--first-parent", f"-{last}", "--date=short", "--format=%H%x1f%ad%x1f%s%x1f%b%x1e", branch],
        cwd=check.ROOT,
        capture_output=True,
        text=True,
    )
    if log.returncode != 0:
        raise check.CannotCompare(log.stderr.strip() or f"git has no branch {branch!r}")
    return parsed(log.stdout)


def history(commits: list[Commit], repeats: int, rounds: int, say: Any = None) -> tuple[list[Point], list[tuple[Commit, str]]]:
    """Each commit's figures, and the commits left out with why."""
    runs: dict[str, list[check.Figures]] = {}
    left_out: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as scratch:
        packages = {commit.sha: check.package_at(commit.sha, Path(scratch) / commit.sha) for commit in commits}
        for round_ in range(max(rounds, 1)):
            for commit in commits:
                if commit.sha in left_out:
                    continue
                if say:
                    say(f"round {round_ + 1}: {commit.sha[:7]} {commit.title}")
                try:
                    runs.setdefault(commit.sha, []).append(check.measured(packages[commit.sha], repeats))
                except check.CannotCompare as error:
                    left_out[commit.sha] = str(error).rsplit(": ", 1)[-1]
    points = [Point(commit, check.fastest(runs[commit.sha])) for commit in commits if commit.sha in runs and commit.sha not in left_out]
    return points, [(commit, left_out[commit.sha]) for commit in commits if commit.sha in left_out]


def as_data(points: list[Point]) -> dict[str, Any]:
    """The history as plain data: what ``--json`` writes and the page reads."""
    assemblies = list(dict.fromkeys(name for point in points for name in point.figures))
    return {
        "labels": {figure: check.LABELS[figure] for figure in SHOWN},
        "figures": list(SHOWN),
        "once": list(ONCE),
        "assemblies": assemblies,
        "commits": [
            {"sha": point.commit.sha, "date": point.commit.date, "title": point.commit.title, "figures": point.figures} for point in points
        ],
    }


def page(data: dict[str, Any]) -> str:
    """The history as one HTML file with its data inside: charts, and the table under them."""
    # "</" can't appear inside a script element, whatever a commit's title says.
    inside = json.dumps(data).replace("</", "<\\/")
    return PAGE.read_text(encoding="utf-8").replace("/*DATA*/null", inside)


def _moved(first: Optional[float], last: Optional[float]) -> str:
    if first is None or last is None or not first or first == last:
        return ""
    return f"{(last - first) / first:+.1%}"


def table(points: list[Point], markdown: bool) -> str:
    """One row per commit, oldest first, of the first assembly's figures; then the change
    from the first row to the last."""
    head = ["Commit", "Date", *(check.LABELS[figure] for figure in SHOWN), "Change"]
    rows = [
        [
            point.commit.sha[:7],
            point.commit.date,
            *(check._number(point.figures.get(FIRST, {}).get(figure)) for figure in SHOWN),
            point.commit.title,
        ]
        for point in points
    ]
    first, last = points[0].figures.get(FIRST, {}), points[-1].figures.get(FIRST, {})
    rows.append(["", "", *(_moved(first.get(figure), last.get(figure)) for figure in SHOWN), "first row to last"])
    if markdown:
        lines = ["| " + " | ".join(head) + " |", "| --- | --- |" + " ---: |" * len(SHOWN) + " --- |"]
        lines += ["| " + " | ".join(cell.replace("|", "\\|") for cell in row) + " |" for row in rows]
        return "\n".join(lines)
    short = [[*row[:-1], row[-1][:60]] for row in rows]
    widths = [max(len(cells[index]) for cells in [head, *short]) for index in range(len(head))]
    return "\n".join(
        "  ".join(f"{cell:<{width}}" if index in (0, 1, len(head) - 1) else f"{cell:>{width}}" for index, (cell, width) in enumerate(zip(cells, widths))).rstrip()
        for cells in [head, *short]
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--last", type=int, default=10, help="how many commits back from the branch's tip (default 10)")
    parser.add_argument("--branch", default="HEAD", help="the branch whose first-parent line is measured (default HEAD)")
    parser.add_argument("--repeats", type=int, default=1, help="timed runs in each measurement; the fastest counts (default 1)")
    parser.add_argument("--rounds", type=int, default=3, help="measurements of each commit, turn about (default 3)")
    parser.add_argument("--json", help="write the history to this file")
    parser.add_argument("--html", help="write the page of charts to this file")
    parser.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    args = parser.parse_args(argv)

    try:
        commits = line(args.branch, max(args.last, 1))
        points, left_out = history(commits, args.repeats, args.rounds, say=lambda text: print(text, file=sys.stderr, flush=True))
    except check.CannotCompare as error:
        print(f"Can't measure: {error}", file=sys.stderr)
        return 2
    if not points:
        print("Can't measure: the benchmark ran on none of the commits.", file=sys.stderr)
        return 2

    data = as_data(points)
    if args.json:
        Path(args.json).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if args.html:
        Path(args.html).write_text(page(data), encoding="utf-8")
    print(table(points, args.markdown))
    print()
    print(f"'{FIRST}', {len(points)} commits, all measured in this run on this machine.")
    for commit, why in left_out:
        print(f"Left out {commit.sha[:7]} ({commit.date}): {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
