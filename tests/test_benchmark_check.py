"""benchmarks/check.py: what it calls the same, better and worse, and when it fails.

The benchmark itself isn't run here: these are the comparison's rules, on made-up figures,
and the shape of the committed baseline.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"


def _loaded() -> Any:
    # By its path: benchmarks/ is a folder of scripts, not a package on the path.
    spec = importlib.util.spec_from_file_location("benchmark_check", _BENCHMARKS / "check.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _loaded()

HARNESS = "with the harness"
LEAN = "harness, lean results"


def _figures(**changed: Any) -> dict[str, Any]:
    return {
        "model_calls": 60,
        "summaries": 0,
        "stream_chunks": 800,
        "stream_bytes_per_chunk": 500,
        "prompt_tokens": 1_000_000,
        "billed_input_tokens": 400_000,
        "largest_prompt": 100_000,
        "loop_ms_per_step": 10.0,
        "harness_ms_per_step": 3.0,
        "cache_breaks": 9,
        **changed,
    }


def _verdicts(rows: list[Any]) -> dict[str, str]:
    return {row.figure: row.verdict for row in rows}


def test_a_size_within_the_margin_is_the_same_and_past_it_is_worse_or_better():
    before = {HARNESS: _figures()}
    now = {HARNESS: _figures(prompt_tokens=1_004_000, billed_input_tokens=403_000, largest_prompt=99_000)}

    verdicts = _verdicts(check.compared(before, now, margin=0.005, time_margin=None))

    assert verdicts["prompt_tokens"] == check.SAME  # +0.4%
    assert verdicts["billed_input_tokens"] == check.WORSE  # +0.75%
    assert verdicts["largest_prompt"] == check.BETTER  # -1%
    assert verdicts["stream_bytes_per_chunk"] == check.SAME


def test_against_the_baseline_better_fails_too_and_says_how_to_record_it():
    before = {HARNESS: _figures()}
    better = check.compared(before, {HARNESS: _figures(prompt_tokens=900_000)}, 0.005, None)
    worse = check.compared(before, {HARNESS: _figures(stream_bytes_per_chunk=15_000)}, 0.005, None)
    same = check.compared(before, {HARNESS: _figures()}, 0.005, None)

    assert check.problems(same, recorded=True) == []
    (gain,) = check.problems(better, recorded=True)
    assert "Better than the baseline" in gain and "--update" in gain and "1,000,000 to 900,000 (-10.0%)" in gain
    (loss,) = check.problems(worse, recorded=True)
    assert "Worse than before" in loss and "bytes per streamed chunk" in loss and "500 to 15,000" in loss


def test_against_a_commit_only_worse_fails():
    before = {HARNESS: _figures()}
    better = check.compared(before, {HARNESS: _figures(prompt_tokens=900_000)}, 0.005, 0.25)
    worse = check.compared(before, {HARNESS: _figures(prompt_tokens=1_100_000)}, 0.005, 0.25)

    assert check.problems(better, recorded=False) == []
    (loss,) = check.problems(worse, recorded=False)
    # Nothing to record against a commit: the advice about --update is the baseline's.
    assert "Worse than before" in loss and "--update" not in loss


def test_times_are_judged_only_when_both_were_measured_here():
    before = {HARNESS: _figures()}
    slower = {HARNESS: _figures(loop_ms_per_step=14.0, harness_ms_per_step=3.5)}

    elsewhere = _verdicts(check.compared(before, slower, 0.005, time_margin=None))
    here = _verdicts(check.compared(before, slower, 0.005, time_margin=0.25))

    # A baseline from another machine can't call a time slow.
    assert elsewhere["loop_ms_per_step"] == elsewhere["harness_ms_per_step"] == check.SHOWN
    assert check.problems(check.compared(before, slower, 0.005, None), recorded=True) == []
    # Measured turn about on one machine, it can: +40% is past the margin, +17% within it.
    assert here["loop_ms_per_step"] == check.WORSE and here["harness_ms_per_step"] == check.SAME


def test_a_different_conversation_compares_nothing_else():
    before = {HARNESS: _figures()}
    now = {HARNESS: _figures(model_calls=61, prompt_tokens=2_000_000)}

    (found,) = check.problems(check.compared(before, now, 0.005, None), recorded=True)

    # The doubled prompt isn't called worse: it is another conversation's.
    assert found.startswith("Not the same conversation") and "model calls" in found and "Worse" not in found


def test_an_assembly_only_now_has_is_new_and_only_the_baseline_must_hold_it():
    before = {HARNESS: _figures()}
    now = {HARNESS: _figures(), LEAN: _figures(prompt_tokens=700_000)}
    rows = check.compared(before, now, 0.005, 0.25)

    assert {row.verdict for row in rows if row.assembly == LEAN} == {check.NEW}
    # A commit from before the assembly existed: nothing to compare, nothing wrong.
    assert check.problems(rows, recorded=False) == []
    (missing,) = check.problems(rows, recorded=True)
    assert LEAN in missing and "--update" in missing


def test_what_is_recorded_leaves_the_times_out():
    recorded = check.recorded_part({HARNESS: _figures()})

    assert "loop_ms_per_step" not in recorded[HARNESS] and "harness_ms_per_step" not in recorded[HARNESS]
    assert recorded[HARNESS]["prompt_tokens"] == 1_000_000 and recorded[HARNESS]["cache_breaks"] == 9


def test_several_runs_count_as_the_fastest_and_their_sizes_have_to_agree():
    first = {HARNESS: _figures(loop_ms_per_step=12.0, harness_ms_per_step=3.0)}
    second = {HARNESS: _figures(loop_ms_per_step=10.5, harness_ms_per_step=3.4)}

    one = check.fastest([first, second])

    assert one[HARNESS]["loop_ms_per_step"] == 10.5 and one[HARNESS]["harness_ms_per_step"] == 3.0
    assert one[HARNESS]["prompt_tokens"] == 1_000_000
    with pytest.raises(check.CannotCompare):
        check.fastest([first, {HARNESS: _figures(prompt_tokens=1_000_001)}])


def test_the_table_is_quiet_when_nothing_moved_and_shows_the_parts_when_something_did():
    before = {HARNESS: _figures()}
    quiet = check.rendered(check.compared(before, {HARNESS: _figures()}, 0.005, None), "Baseline", markdown=False)
    moved = check.rendered(
        check.compared(before, {HARNESS: _figures(prompt_tokens=1_100_000, cache_breaks=11)}, 0.005, None),
        "Baseline",
        markdown=True,
    )

    assert "Calls that lost the prompt cache" not in quiet and "%" not in quiet
    assert "| Prompt tokens sent | 1,000,000 | 1,100,000 | +10.0% | worse |" in moved
    assert "| Calls that lost the prompt cache | 9 | 11 | +22.2% |  |" in moved


def test_the_committed_baseline_holds_what_the_check_decides_on_and_no_times():
    baseline = json.loads((_BENCHMARKS / "baseline.json").read_text(encoding="utf-8"))

    assert set(baseline) == {HARNESS, LEAN}
    for figures in baseline.values():
        assert all(key in figures for key in (*check.WORK, *check.SIZES, *check.PARTS))
        assert not any(key in figures for key in check.TIMES)
