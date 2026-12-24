"""Whether a change made the harness cost more or do less: the benchmarks against before.

Run from the repository root, after any change to the harness:

    .venv/bin/python benchmarks/check.py                  # against the committed baseline
    .venv/bin/python benchmarks/check.py --update         # a meant change: record the new figures
    .venv/bin/python benchmarks/check.py --against main   # against another commit, measured here
    .venv/bin/python benchmarks/check.py --markdown       # the table, for a pull request

Two benchmarks, neither with a model to pay. ``long_turn.py`` is one long conversation.
``business/scripted.py`` is a set of office tasks and of provider faults: whether each task
still comes out right, what it sends and bills, how many of the records it rests on the model
can still see, and which faults a run gets over.

They measure two kinds of figure, and they are checked differently.

Sizes (prompt tokens, billed input tokens, the largest prompt, the bytes of a streamed
chunk) come out the same on every machine and with every supported version of the
dependencies. They are compared with ``baseline.json``, which is committed. Past the margin,
more is a regression and less means the baseline is out of date: either fails, and
``--update`` records what the code does now. A change in what a turn costs is then a line
in the pull request's diff.

Times depend on the machine, so a file can't judge them. ``--against`` measures another
commit's package on this machine, with this script, turn about with the working tree's,
and compares the times as well as the sizes. There only worse fails.

Exit status: 0 nothing to do, 1 a figure is worse or the baseline is out of date, 2 the
comparison couldn't be made.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "business"))

import figures as business  # noqa: E402

ROOT = HERE.parent
BASELINE = HERE / "baseline.json"
BENCHMARK = HERE / "long_turn.py"
BUSINESS = HERE / "business" / "scripted.py"
BUSINESS_BASELINE = HERE / "business" / "baseline.json"

# What makes it the same conversation: if one of these differs, nothing else compares.
WORK = ("model_calls", "summaries", "stream_chunks")
# Less is better, and the same on every machine: these decide against the baseline.
SIZES = ("prompt_tokens", "billed_input_tokens", "largest_prompt", "stream_bytes_per_chunk")
# Less is better, on one machine: these decide only against a commit measured here.
TIMES = ("loop_ms_per_step", "harness_ms_per_step")
# Shown beside them, never judged: where the sizes come from.
PARTS = (
    "cache_breaks",
    "billed_new_content",
    "billed_cache_reads",
    "billed_again_after_a_tool_load",
    "billed_again_after_masking",
    "tool_tokens_per_call",
    "instruction_tokens_per_call",
    "result_tokens",
)

LABELS = {
    "model_calls": "Model calls",
    "summaries": "Summaries",
    "stream_chunks": "Streamed chunks",
    "prompt_tokens": "Prompt tokens sent",
    "billed_input_tokens": "Input tokens billed, with a prompt cache",
    "largest_prompt": "Largest single prompt, in tokens",
    "stream_bytes_per_chunk": "Bytes per streamed chunk",
    "loop_ms_per_step": "Event-loop time per model step, ms",
    "harness_ms_per_step": "of which inside harness code, ms",
    "cache_breaks": "Calls that lost the prompt cache",
    "billed_new_content": "Billed: content sent for the first time",
    "billed_cache_reads": "Billed: the cached start of each call",
    "billed_again_after_a_tool_load": "Billed: written again after a tool load",
    "billed_again_after_masking": "Billed: written again after masking",
    "tool_tokens_per_call": "Tool declarations per call, in tokens",
    "instruction_tokens_per_call": "Instruction per call, in tokens",
    "result_tokens": "Tool results in prompts, in tokens",
}

SAME, BETTER, WORSE, DIFFERENT, NEW, SHOWN = "same", "better", "worse", "different", "new", ""

Figures = dict[str, dict[str, Any]]


class CannotCompare(Exception):
    """The comparison couldn't be made: its message says why."""


@dataclass(frozen=True)
class Row:
    """One figure of one assembly, before and now, and what the comparison says of it."""

    assembly: str
    figure: str
    before: Optional[float]
    now: Optional[float]
    verdict: str

    @property
    def change(self) -> Optional[float]:
        """How much it moved, as a share of what it was. None with nothing to measure from."""
        if self.before is None or self.now is None or not self.before:
            return None
        return (self.now - self.before) / self.before


def _judged(before: float, now: float, margin: float) -> str:
    if now > before * (1 + margin):
        return WORSE
    if now < before * (1 - margin):
        return BETTER
    return SAME


def compared(before: Figures, now: Figures, margin: float, time_margin: Optional[float]) -> list[Row]:
    """Each figure of each assembly, with its verdict.

    ``margin`` and ``time_margin`` are shares (0.005 is half a percent). With no
    ``time_margin`` the two were not measured on one machine: times are shown, not judged.
    """
    rows: list[Row] = []
    for assembly in dict.fromkeys([*before, *now]):
        was, is_now = before.get(assembly), now.get(assembly)
        if was is None or is_now is None:
            # An assembly only one side has: the lean one, on a commit from before it.
            verdict = NEW if was is None else DIFFERENT
            held = is_now if is_now is not None else was
            assert held is not None
            for figure in (*WORK, *SIZES):
                value = held.get(figure)
                rows.append(Row(assembly, figure, None if was is None else value, None if is_now is None else value, verdict))
            continue
        for figure in WORK:
            rows.append(Row(assembly, figure, was.get(figure), is_now.get(figure), SAME if was.get(figure) == is_now.get(figure) else DIFFERENT))
        for figure in SIZES:
            rows.append(_row(assembly, figure, was, is_now, margin))
        for figure in TIMES:
            rows.append(_row(assembly, figure, was, is_now, time_margin))
        for figure in PARTS:
            rows.append(_row(assembly, figure, was, is_now, None))
    return rows


def _row(assembly: str, figure: str, was: dict[str, Any], is_now: dict[str, Any], margin: Optional[float]) -> Row:
    before, now = was.get(figure), is_now.get(figure)
    if before is None and now is None:
        return Row(assembly, figure, None, None, SHOWN)
    if margin is None or before is None or now is None:
        return Row(assembly, figure, before, now, SHOWN)
    return Row(assembly, figure, before, now, _judged(before, now, margin))


def problems(rows: list[Row], recorded: bool) -> list[str]:
    """Why the check fails, in sentences; none when it passes.

    ``recorded``: the comparison is with the committed baseline, which has to say what the
    code does, so better fails too, and so does an assembly it doesn't hold.
    """
    found: list[str] = []
    different = [row for row in rows if row.verdict == DIFFERENT]
    if different:
        names = ", ".join(sorted({f"{LABELS[row.figure].lower()} of '{row.assembly}'" for row in different}))
        found.append(
            f"Not the same conversation as before ({names}), so nothing else compares."
            + (" If the benchmark itself was changed, record a new baseline with --update." if recorded else "")
        )
        return found
    worse = [row for row in rows if row.verdict == WORSE]
    if worse:
        found.append(
            "Worse than before: "
            + "; ".join(f"{LABELS[row.figure].lower()} of '{row.assembly}' {_moved(row)}" for row in worse)
            + "."
            + (" If that is the price of the change, record it with --update and say so in the pull request." if recorded else "")
        )
    if recorded:
        better = [row for row in rows if row.verdict == BETTER]
        new = sorted({row.assembly for row in rows if row.verdict == NEW})
        if better:
            found.append(
                "Better than the baseline: "
                + "; ".join(f"{LABELS[row.figure].lower()} of '{row.assembly}' {_moved(row)}" for row in better)
                + ". Record it with --update and commit benchmarks/baseline.json, so the gain is kept."
            )
        if new:
            found.append(f"The baseline has no figures for {', '.join(repr(name) for name in new)}: record them with --update.")
    return found


def _moved(row: Row) -> str:
    change = row.change
    return f"{_number(row.before)} to {_number(row.now)}" + (f" ({change:+.1%})" if change is not None else "")


def _number(value: Optional[float]) -> str:
    if value is None:
        return "–"
    return f"{value:,.2f}" if isinstance(value, float) and not value.is_integer() else f"{int(value):,}"


def _change(row: Row) -> str:
    change = row.change
    if change is None or row.before == row.now:
        return ""
    return f"{change:+.2%}" if abs(change) < 0.001 else f"{change:+.1%}"


def rendered(rows: list[Row], before: str, markdown: bool, parts: bool = False) -> str:
    """The comparison as a table for a terminal, or as Markdown for a pull request. Where
    the sizes come from is shown for an assembly whose sizes moved, or with ``parts``."""
    lines: list[str] = []
    for assembly in dict.fromkeys(row.assembly for row in rows):
        own = [row for row in rows if row.assembly == assembly]
        if not parts and all(row.verdict in (SAME, SHOWN) for row in own):
            own = [row for row in own if row.figure not in PARTS]
        cells = [(LABELS[row.figure], _number(row.before), _number(row.now), _change(row), row.verdict) for row in own]
        if markdown:
            lines += [f"**{assembly}**", "", f"| | {before} | Now | Change | |", "| --- | ---: | ---: | ---: | --- |"]
            lines += [f"| {label} | {was} | {now} | {change} | {verdict} |" for label, was, now, change, verdict in cells]
            lines.append("")
            continue
        widths = [max(len(cell[index]) for cell in [("", before, "Now", "Change", ""), *cells]) for index in range(5)]
        lines.append(assembly)
        lines.append(f"  {'':{widths[0]}}  {before:>{widths[1]}}  {'Now':>{widths[2]}}  {'Change':>{widths[3]}}")
        for label, was, now, change, verdict in cells:
            lines.append(f"  {label:{widths[0]}}  {was:>{widths[1]}}  {now:>{widths[2]}}  {change:>{widths[3]}}  {verdict}".rstrip())
        lines.append("")
    return "\n".join(lines).rstrip()


def recorded_part(figures: Figures) -> Figures:
    """What of a measurement is the same on every machine: all of it but the times."""
    return {assembly: {key: value for key, value in own.items() if key not in TIMES} for assembly, own in figures.items()}


def measured(package: Path, repeats: int) -> Figures:
    """What the benchmark measures of the package in ``package`` (a ``src`` directory), on
    this machine. The script is always this checkout's: one conversation, whichever
    harness runs it."""
    path = os.pathsep.join(part for part in (str(package), os.environ.get("PYTHONPATH", "")) if part)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "figures.json"
        ran = subprocess.run(
            [sys.executable, str(BENCHMARK), "--no-plain", "--repeats", str(repeats), "--json", str(out)],
            cwd=ROOT,
            env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
        )
        if ran.returncode != 0 or not out.is_file():
            last = (ran.stderr.strip().splitlines() or ["it wrote no figures"])[-1]
            raise CannotCompare(f"the benchmark didn't run on {package}: {last}")
        return json.loads(out.read_text(encoding="utf-8"))


def business_measured(package: Path) -> Figures:
    """What the scripted business tasks measure of the package in ``package``."""
    path = os.pathsep.join(part for part in (str(package), os.environ.get("PYTHONPATH", "")) if part)
    with tempfile.TemporaryDirectory() as scratch:
        out = Path(scratch) / "figures.json"
        ran = subprocess.run(
            [sys.executable, str(BUSINESS), "--json", str(out)],
            cwd=ROOT, env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True,
        )
        if ran.returncode != 0 or not out.is_file():
            last = (ran.stderr.strip().splitlines() or ["it wrote no figures"])[-1]
            raise CannotCompare(f"the business tasks didn't run on {package}: {last}")
        return json.loads(out.read_text(encoding="utf-8"))


def package_at(commit: str, into: Path) -> Path:
    """That commit's ``src``, unpacked under ``into``."""
    archive = subprocess.run(["git", "archive", "--format=tar", commit, "src"], cwd=ROOT, capture_output=True)
    if archive.returncode != 0:
        raise CannotCompare(archive.stderr.decode(errors="replace").strip() or f"git has no commit {commit!r}")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(into, filter="data")
    return into / "src"


def fastest(runs: list[Figures]) -> Figures:
    """Several measurements of one package as one: the fastest of each time. Their sizes
    are the same, or the measurement can't be trusted."""
    first = runs[0]
    for other in runs[1:]:
        if recorded_part(other) != recorded_part(first):
            raise CannotCompare("two runs of the same code measured different sizes: the benchmark is not repeatable here")
    return {
        assembly: {key: min(run[assembly][key] for run in runs) if key in TIMES else value for key, value in own.items()}
        for assembly, own in first.items()
    }


def _against(commit: str, repeats: int, rounds: int) -> tuple[Figures, Figures]:
    """That commit's figures and the working tree's, measured turn about so that neither
    has the machine at a quieter moment."""
    with tempfile.TemporaryDirectory() as scratch:
        theirs = package_at(commit, Path(scratch))
        before: list[Figures] = []
        now: list[Figures] = []
        for _ in range(rounds):
            before.append(measured(theirs, repeats))
            now.append(measured(ROOT / "src", repeats))
    return fastest(before), fastest(now)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--against", metavar="COMMIT", help="measure this commit here too and compare with it, times included")
    parser.add_argument("--update", action="store_true", help="record what the code does now as the baseline")
    parser.add_argument("--margin", type=float, default=0.5, help="percent a size may move and count as the same (default 0.5)")
    parser.add_argument("--time-margin", type=float, default=25.0, help="with --against: percent a time may be slower and count as the same (default 25)")
    parser.add_argument("--repeats", type=int, help="timed runs in each measurement; the fastest counts (default 1, with --against 5)")
    parser.add_argument("--rounds", type=int, default=2, help="with --against: measurements of each side, turn about (default 2)")
    parser.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    parser.add_argument("--all", action="store_true", help="show where the sizes come from even when none moved")
    args = parser.parse_args(argv)
    if args.update and args.against:
        parser.error("--update records the working tree's figures; it takes no --against")

    try:
        if args.against:
            before, now = _against(args.against, args.repeats or 5, max(args.rounds, 1))
            rows = compared(before, now, args.margin / 100, args.time_margin / 100)
            print(rendered(rows, args.against, args.markdown, args.all))
            found = problems(rows, recorded=False)
            with tempfile.TemporaryDirectory() as scratch:
                # Side by side: these are sizes, which a busy machine doesn't change.
                with ThreadPoolExecutor(2) as pool:
                    earlier, tasks = pool.map(business_measured, (package_at(args.against, Path(scratch)), ROOT / "src"))
            print(f"\n{args.against}:\n\n{business.rendered(earlier)}\n\nNow:")
            found += business.differences(earlier, tasks, args.margin / 100, recorded=False)
        else:
            now, tasks = measured(ROOT / "src", args.repeats or 1), business_measured(ROOT / "src")
            if args.update:
                earlier = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.is_file() else {}
                BASELINE.write_text(json.dumps(recorded_part(now), indent=2) + "\n", encoding="utf-8")
                print(rendered(compared(earlier, now, args.margin / 100, None), "Baseline", args.markdown, args.all))
                BUSINESS_BASELINE.write_text(json.dumps(tasks, indent=1) + "\n", encoding="utf-8")
                print(f"\n{business.rendered(tasks)}")
                print(f"\nRecorded in {BUSINESS_BASELINE.relative_to(ROOT)} and {BASELINE.relative_to(ROOT)}: commit them with the change.")
                return 0
            for baseline in (BASELINE, BUSINESS_BASELINE):
                if not baseline.is_file():
                    raise CannotCompare(f"there is no {baseline.relative_to(ROOT)}: record one with --update")
            before = json.loads(BASELINE.read_text(encoding="utf-8"))
            rows = compared(before, now, args.margin / 100, None)
            print(rendered(rows, "Baseline", args.markdown, args.all))
            found = problems(rows, recorded=True)
            found += business.differences(json.loads(BUSINESS_BASELINE.read_text(encoding="utf-8")), tasks, args.margin / 100, recorded=True)
        print(f"\n{business.rendered(tasks)}")
    except CannotCompare as error:
        print(f"Can't compare: {error}", file=sys.stderr)
        return 2

    print()
    if found:
        print("\n".join(found))
        return 1
    if args.against:
        print(f"Nothing is worse than at {args.against}.")
    else:
        print("The sizes are what the baseline says. Times are this machine's: compare them with --against <commit>.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
