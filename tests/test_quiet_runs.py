"""A run that has gone quiet is named in the log, once (runs/quiet_watch.py)."""

from __future__ import annotations

import asyncio
import logging

from harness.runs.quiet_watch import note_quiet_runs, watching_quiet_runs
from harness.runs.registry import RunRegistry, RunStatus

KEY = ("app", "u1", "s1")
OTHER = ("app", "u2", "s2")


def _running(registry: RunRegistry, key: tuple[str, str, str], last_frame_at: float):
    run = registry.reserve(key)
    registry.begin(key, run.id)
    run.last_frame_at = last_frame_at
    return run


def test_only_a_running_run_that_said_nothing_for_that_long_is_quiet():
    registry = RunRegistry()
    stuck = _running(registry, KEY, last_frame_at=100.0)
    _running(registry, OTHER, last_frame_at=950.0)
    reserved = registry.reserve(("app", "u3", "s3"))
    reserved.last_frame_at = 0.0
    assert registry.quiet_runs(600.0, now=1000.0) == [(stuck, 900.0)]
    # A frame is what a run at work has to show for itself.
    stuck.add_frame("data: {}\n\n")
    assert stuck not in [run for run, _ in registry.quiet_runs(600.0)]


def test_a_run_that_ended_is_no_longer_quiet():
    registry = RunRegistry()
    run = _running(registry, KEY, last_frame_at=100.0)
    run.end(RunStatus.FINISHED)
    assert registry.quiet_runs(600.0, now=1000.0) == []


def test_a_quiet_run_is_named_once(caplog):
    registry = RunRegistry()
    run = _running(registry, KEY, last_frame_at=100.0)
    with caplog.at_level(logging.WARNING, logger="harness.runs.quiet_watch"):
        told = note_quiet_runs(registry, 600.0, set(), now=1000.0)
        told = note_quiet_runs(registry, 600.0, told, now=1060.0)
    assert [record.getMessage() for record in caplog.records] == [f"run {run.id} has produced nothing for 900 s"]
    assert told == {run.id}


def test_a_run_that_came_back_and_went_quiet_again_is_named_again(caplog):
    registry = RunRegistry()
    run = _running(registry, KEY, last_frame_at=100.0)
    with caplog.at_level(logging.WARNING, logger="harness.runs.quiet_watch"):
        told = note_quiet_runs(registry, 600.0, set(), now=1000.0)
        run.last_frame_at = 1050.0
        told = note_quiet_runs(registry, 600.0, told, now=1100.0)
        assert told == set()
        note_quiet_runs(registry, 600.0, told, now=1700.0)
    assert len(caplog.records) == 2


def test_the_watch_looks_for_as_long_as_its_block_runs(caplog):
    async def go() -> None:
        registry = RunRegistry()
        _running(registry, KEY, last_frame_at=0.0)
        async with watching_quiet_runs(registry, 600.0, every_seconds=0.01):
            await asyncio.sleep(0.1)

    with caplog.at_level(logging.WARNING, logger="harness.runs.quiet_watch"):
        asyncio.run(go())
    assert len(caplog.records) == 1
