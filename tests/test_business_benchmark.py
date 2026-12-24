"""The business benchmark's scoring, which its figures stand on: no model, no network."""

import importlib
import json
import pathlib
import sys

import pytest

FOLDER = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "business"


@pytest.fixture(scope="module")
def benchmark():
    """The benchmark's modules, imported from its folder and gone again after."""
    names = ("company", "tasks")
    sys.path.insert(0, str(FOLDER))
    try:
        yield tuple(importlib.import_module(name) for name in names)
    finally:
        sys.path.remove(str(FOLDER))
        for name in names:
            sys.modules.pop(name, None)


def _reply(answer: dict) -> str:
    return "Here it is.\n\nRESULT: " + json.dumps(answer)


def test_the_right_answer_passes_and_a_wrong_or_missing_one_does_not(benchmark):
    company, tasks = benchmark
    for task in tasks.TASKS:
        records = company.company(1)
        right = task.expected(records)
        records.writes.extend(task.writes(records))
        assert tasks.score(task, records, _reply(right)) == (True, ""), task.id
        first = next(iter(right))
        assert not tasks.score(task, records, _reply({**right, first: "nothing"}))[0], task.id
        assert not tasks.score(task, records, "All done.")[0], task.id


def test_a_key_may_carry_the_unit_the_question_gave_it(benchmark):
    _, tasks = benchmark
    assert tasks.result_of('RESULT: {"billed (EUR)": 12.5}') == {"billed": 12.5}


def test_a_write_missed_or_not_asked_for_fails_the_task(benchmark):
    company, tasks = benchmark
    task = next(task for task in tasks.TASKS if task.id == "reminders")
    records = company.company(1)
    wanted = task.writes(records)
    assert len(wanted) > 1
    records.writes.extend(wanted[1:])
    assert not tasks.score(task, records, _reply(task.expected(records)))[0]


def test_a_seed_always_gives_the_same_company(benchmark):
    company, _ = benchmark
    assert company.company(3).records == company.company(3).records
    assert company.company(3).records != company.company(4).records
