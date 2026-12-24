"""What the business benchmark's figures stand on: its scoring, its plans, how its provider
counts a prompt cache, and what counts as moved. No model, no network."""

import importlib
import json
import pathlib
import sys

import pytest

FOLDER = pathlib.Path(__file__).resolve().parents[1] / "benchmarks" / "business"


@pytest.fixture(scope="module")
def benchmark():
    """The benchmark's modules, imported from its folder and gone again after."""
    names = ("company", "tasks", "provider", "plans", "figures")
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
    company, tasks, *_ = benchmark
    for task in tasks.TASKS:
        records = company.company(1)
        right = task.expected(records)
        records.writes.extend(task.writes(records))
        assert tasks.score(task, records, _reply(right)) == (True, ""), task.id
        first = next(iter(right))
        assert not tasks.score(task, records, _reply({**right, first: "nothing"}))[0], task.id
        assert not tasks.score(task, records, "All done.")[0], task.id


def test_a_key_may_carry_the_unit_the_question_gave_it(benchmark):
    _, tasks, *_ = benchmark
    assert tasks.result_of('RESULT: {"billed (EUR)": 12.5}') == {"billed": 12.5}


def test_a_write_missed_or_not_asked_for_fails_the_task(benchmark):
    company, tasks, *_ = benchmark
    task = next(task for task in tasks.TASKS if task.id == "reminders")
    records = company.company(1)
    wanted = task.writes(records)
    assert len(wanted) > 1
    records.writes.extend(wanted[1:])
    assert not tasks.score(task, records, _reply(task.expected(records)))[0]


def test_a_seed_always_gives_the_same_company(benchmark):
    company, *_ = benchmark
    assert company.company(3).records == company.company(3).records
    assert company.company(3).records != company.company(4).records


def test_every_task_has_a_plan_and_every_plan_a_task(benchmark):
    _, tasks, _, plans, _ = benchmark
    assert set(plans.WORK) == {task.id for task in tasks.TASKS}


def _message(role: str, text: str, marked: bool = False) -> dict:
    if not marked:
        return {"role": role, "content": text}
    return {"role": role, "content": [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}]}


def _sent(provider, *requests: list[dict]):
    one = provider.Provider(iter(()))
    for messages in requests:
        one._count({"tools": [], "messages": messages})
    return one.sent


def test_the_cache_reads_a_marked_prefix_back_though_the_mark_moved_on(benchmark):
    provider = benchmark[2]
    first = [_message("system", "Rules. " * 50), _message("user", "Question. " * 50, marked=True)]
    then = [first[0], _message("user", "Question. " * 50), _message("tool", "Rows. " * 50, marked=True)]
    alone, both = _sent(provider, first), _sent(provider, first, then)
    assert alone.read == 0 and alone.written == alone.prompt
    assert both.read == alone.prompt
    assert both.written == both.prompt - both.read and both.fresh == 0


def test_a_changed_start_or_no_mark_reads_nothing_back(benchmark):
    provider = benchmark[2]
    marked = [_message("system", "Rules. " * 50, marked=True)]
    assert _sent(provider, marked, [_message("system", "Other rules. " * 50, marked=True)]).read == 0
    unmarked = _sent(provider, marked, [_message("system", "Rules. " * 50)])
    assert unmarked.read == 0 and unmarked.fresh > 0


def test_a_write_too_many_blocks_back_is_not_found(benchmark):
    provider = benchmark[2]
    first = [_message("system", "Rules.", marked=True)]
    then = [_message("system", "Rules."), *(_message("tool", f"row {n}") for n in range(provider.LOOKBACK_BLOCKS)), _message("tool", "end", marked=True)]
    assert _sent(provider, first, then).read == 0


def test_the_baseline_fails_on_any_move_and_a_commit_only_on_a_worse_one(benchmark):
    figures = benchmark[4]
    before = {"a | harness": {"passed": True, "model_calls": 5, "prompt_tokens": 1000}}

    def moved(recorded: bool, **now) -> list[str]:
        return figures.differences(before, {"a | harness": {**before["a | harness"], **now}}, 0.005, recorded)

    assert moved(True) == moved(True, prompt_tokens=1004) == []
    assert moved(True, prompt_tokens=900) and not moved(False, prompt_tokens=900)
    assert moved(False, prompt_tokens=1100) and moved(False, model_calls=6) and moved(False, passed=False)
    assert figures.differences(before, {}, 0.005, True) and not figures.differences({}, before, 0.005, False)


def test_a_run_that_finishes_now_is_not_worse_for_its_extra_calls(benchmark):
    figures = benchmark[4]
    failed, finished = {"passed": False, "model_calls": 3}, {"passed": True, "model_calls": 7}
    assert figures.differences({"a | harness": failed}, {"a | harness": finished}, 0.005, False) == []
    assert figures.differences({"a | harness": finished}, {"a | harness": failed}, 0.005, False)
