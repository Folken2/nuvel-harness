"""The run registry, the loop guard's counting and the voice tally: guarantees the docs
state, pinned here."""

import asyncio
import random
from datetime import datetime, timezone

import pytest
from google.adk.events import Event
from google.genai import types

from harness.runs.loop_guard import Step, repeats, repeats_of_call, steps_of, stopped_at, refusal
from harness.runs.registry import TASK_SESSION_MARK, RunActive, RunKey, RunNotReserved, RunRegistry, RunStatus, RunsFull
from harness.runs.steering import Steer, steer_event
from harness.voice import AudioUsage, UsageTally

KEY: RunKey = ("app", "u1", "s1")
TASK: RunKey = ("app", "u1", f"s1{TASK_SESSION_MARK}t1")
INV = "inv1"


# The registry.


def test_one_run_per_session_and_a_finished_one_can_be_replaced():
    async def scenario():
        registry = RunRegistry()
        run = registry.reserve(KEY)
        with pytest.raises(RunActive):
            registry.reserve(KEY)
        registry.begin(KEY, run.id)
        assert run.status is RunStatus.RUNNING
        run.end(RunStatus.FINISHED)
        again = registry.reserve(KEY)
        assert again.id != run.id and registry.get(KEY) is again

    asyncio.run(scenario())


def test_begin_takes_only_the_reserved_run_by_its_id():
    async def scenario():
        registry = RunRegistry()
        run = registry.reserve(KEY)
        with pytest.raises(RunNotReserved):
            registry.begin(KEY, "another id")
        registry.begin(KEY, run.id)
        with pytest.raises(RunNotReserved):
            registry.begin(KEY, run.id)

    asyncio.run(scenario())


def test_the_live_cap_counts_a_persons_runs_but_not_background_tasks():
    async def scenario():
        registry = RunRegistry(max_live_runs=1)
        registry.reserve(KEY)
        with pytest.raises(RunsFull):
            registry.reserve(("app", "u1", "s2"))
        # A task's session is never refused and isn't counted.
        registry.reserve(TASK)
        assert registry.live_runs() == 1

    asyncio.run(scenario())
    with pytest.raises(ValueError):
        RunRegistry(max_live_runs=0)


def test_stop_ends_a_reserved_run_and_marks_a_running_one_stopped_when_it_ends():
    async def scenario():
        registry = RunRegistry()
        reserved = registry.reserve(KEY)
        assert registry.stop(KEY) and reserved.status is RunStatus.STOPPED
        assert not registry.stop(KEY)

        running = registry.reserve(KEY)
        registry.begin(KEY, running.id)
        assert registry.stop(KEY) and running.status is RunStatus.RUNNING
        # The driver reports how it ended; a stop asked for wins.
        running.end(RunStatus.FINISHED)
        assert running.status is RunStatus.STOPPED

    asyncio.run(scenario())


def test_a_steer_reaches_only_a_live_run():
    async def scenario():
        registry = RunRegistry()
        assert not registry.steer(KEY, Steer(id="m1", text="hi"))
        run = registry.reserve(KEY)
        assert registry.steer(KEY, Steer(id="m1", text="hi"))
        run.end(RunStatus.FINISHED)
        assert not registry.steer(KEY, Steer(id="m2", text="again"))

    asyncio.run(scenario())


def test_a_delete_stops_the_session_and_its_tasks_and_drops_their_frames():
    async def scenario():
        registry = RunRegistry()
        parent = registry.reserve(KEY)
        task = registry.reserve(TASK)
        other = registry.reserve(("app", "u1", "s2"))
        parent.add_frame("data: {}\n\n")
        registry.stop_all_of("app", "u1", "s1")
        assert registry.get(KEY) is None and registry.get(TASK) is None
        assert parent.frames == [] and task.status is RunStatus.STOPPED
        assert registry.get(("app", "u1", "s2")) is other

    asyncio.run(scenario())


def test_until_driven_ends_a_run_failed_when_its_start_breaks():
    async def scenario():
        registry = RunRegistry()
        run = registry.reserve(KEY)
        registry.begin(KEY, run.id)
        with pytest.raises(RuntimeError):
            with registry.until_driven(KEY, run):
                raise RuntimeError("boom")
        assert run.status is RunStatus.FAILED
        # A restored run is forgotten too, so the session can be resumed.
        restored = registry.restore(KEY, 0.0)
        with pytest.raises(RuntimeError):
            with registry.until_driven(KEY, restored, restored=True):
                raise RuntimeError("boom")
        assert registry.get(KEY) is None

    asyncio.run(scenario())


def test_a_steer_stays_after_the_event_it_follows_once_both_are_rounded_to_microseconds():
    # A store that keeps microseconds (ADK's on Postgres) makes a datetime of each
    # timestamp, and events with the same one come back in no set order. A step of 1e-6
    # lands on the same microsecond for about one timestamp in twenty around now.
    def stored(seconds: float) -> datetime:
        return datetime.fromtimestamp(seconds, timezone.utc)

    rng = random.Random(50)
    for _ in range(20_000):
        last = Event(invocation_id=INV, author="model", timestamp=1_796_738_000 + rng.random() * 100_000_000)
        steered = steer_event(Steer(id="m1", text="hi"), INV, last)
        assert stored(steered.timestamp) > stored(last.timestamp), last.timestamp


# The loop guard.


def _call(call_id: str, name: str, args: dict) -> types.Part:
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))


def _answer(call_id: str, name: str, response: dict) -> types.Part:
    return types.Part(function_response=types.FunctionResponse(id=call_id, name=name, response=response))


def _event(author: str, *parts: types.Part, invocation: str = INV) -> Event:
    return Event(invocation_id=invocation, author=author, content=types.Content(role="model", parts=list(parts)))


def _rounds(results: list[dict]) -> list[Event]:
    events = []
    for index, result in enumerate(results):
        events.append(_event("agent", _call(f"c{index}", "poll", {"job": 1})))
        events.append(_event("agent", _answer(f"c{index}", "poll", result)))
    return events


def test_the_same_call_with_the_same_result_counts_and_a_changed_result_does_not():
    same = steps_of(_rounds([{"s": "busy"}] * 4), INV)
    assert repeats(same, len(same) - 1) == 4
    moving = steps_of(_rounds([{"s": 1}, {"s": 2}, {"s": 3}, {"s": 4}]), INV)
    assert repeats(moving, len(moving) - 1) == 1


def test_a_short_cycle_counts_its_rounds():
    events = []
    for index in range(3):
        events.append(_event("agent", _call(f"a{index}", "open", {"p": 1})))
        events.append(_event("agent", _answer(f"a{index}", "open", {"ok": 1})))
        events.append(_event("agent", _call(f"b{index}", "close", {"p": 1})))
        events.append(_event("agent", _answer(f"b{index}", "close", {"ok": 1})))
    steps = steps_of(events, INV)
    assert repeats(steps, len(steps) - 1) == 3
    assert repeats_of_call(steps, "b2") == 3 and repeats_of_call(steps, "missing") == 1


def test_the_persons_answer_starts_the_count_again_and_exempt_tools_and_other_runs_are_left_out():
    events = _rounds([{"s": "busy"}] * 3)
    events.append(_event("user", _answer("q1", "ask_person", {"answer": "go on"})))
    events += _rounds([{"s": "busy"}])
    assert repeats(steps_of(events, INV), 0) == 1
    assert steps_of(_rounds([{"s": "busy"}] * 3), INV, exempt={"poll"}) == []
    assert steps_of(_rounds([{"s": "busy"}] * 3), "another run") == []


def test_calls_made_side_by_side_repeat_nothing_until_their_results_are_back():
    first, second = Step("c1", "x", None), Step("c2", "x", None)
    assert not first.same_as(second)
    assert first.same_as(Step("c0", "x", "r")) and not first.same_as(Step("c0", "y", "r"))


def test_a_refused_call_on_the_last_step_says_how_many_times():
    events = _rounds([{"s": "busy"}])
    events.append(_event("agent", _call("c9", "poll", {"job": 1})))
    events.append(_event("agent", _answer("c9", "poll", refusal("poll", 6))))
    assert stopped_at(events, INV) == 6
    # Once the model has moved on, the refusal was answered.
    events.append(_event("agent", types.Part(text="I'll ask.")))
    assert stopped_at(events, INV) is None


def test_loop_guard_incremental_scan_handles_growth_and_replaced_history():
    from harness.plugins.loop_guard import LoopGuardPlugin
    from harness.runs.loop_guard import LoopSettings

    plugin = LoopGuardPlugin(LoopSettings(note_at=3, stop_at=5))
    events = _rounds([{"s": "busy"}] * 2)
    assert len(plugin._steps(events, INV)) == 2
    events.extend(_rounds([{"s": "busy"}]))
    assert repeats(plugin._steps(events, INV), 2) == 3
    # Replaced or compacted history invalidates the incremental cursor cleanly.
    shorter = _rounds([{"s": "fresh"}])
    assert repeats(plugin._steps(shorter, INV), 0) == 1


# The voice tally.


def test_a_tally_adds_up_one_kind_and_refuses_to_add_seconds_to_characters():
    tally = UsageTally()
    assert tally.amount == 0 and tally.model is None
    tally(AudioUsage("speech_to_text", "stt-1", 0.01, 2.5))
    tally(AudioUsage("speech_to_text", "stt-1", 0.02, 1.5))
    assert tally.amount == 4.0 and tally.cost_usd == pytest.approx(0.03)

    tally(AudioUsage("text_to_speech", "tts-1", 0.05, 120))
    with pytest.raises(ValueError):
        _ = tally.amount
    assert tally.amount_of("speech_to_text") == 4.0 and tally.amount_of("text_to_speech") == 120
    assert tally.model == "tts-1" and tally.cost_usd == pytest.approx(0.08)
