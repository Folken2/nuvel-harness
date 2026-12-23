"""An ended run's frames are held packed, and read back whole (runs/packed_frames.py)."""

import asyncio
import json
import logging

import pytest

from harness.runs.registry import Run, RunRegistry, RunStatus

KEY = ("app", "ada", "chat")


def fragment(text: str) -> str:
    event = {
        "invocationId": "e-7f0c",
        "author": "agent",
        "partial": True,
        "content": {"role": "model", "parts": [{"text": text}]},
        "usageMetadata": {"promptTokenCount": 1200, "candidatesTokenCount": 1},
        "actions": {"stateDelta": {}, "artifactDelta": {}, "requestedAuthConfigs": {}},
    }
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


def streamed(words: int) -> list[str]:
    return [fragment(f"pàgina {i} ✓ ") for i in range(words)]


def running(frames: list[str]) -> Run:
    run = Run(id="r", status=RunStatus.RUNNING)
    for frame in frames:
        run.add_frame(frame)
    return run


async def read(run: Run, after: int = 0) -> list[str]:
    return [frame async for frame in run.frames_from(after)]


def held(run: Run) -> int:
    """The bytes the run holds: its frames, or what they were packed to."""
    return sum(len(f) for f in run._frames) + len(run._packed or b"")


@pytest.mark.parametrize("status", [RunStatus.FINISHED, RunStatus.STOPPED, RunStatus.FAILED])
def test_an_ended_run_holds_a_small_part_and_reads_back_whole(status: RunStatus):
    frames = streamed(2000)
    run = running(frames)
    before = held(run)
    run.end(status)
    assert held(run) < before / 10
    assert asyncio.run(read(run)) == frames
    assert asyncio.run(read(run, after=1500)) == frames[1500:]
    assert run.frames == frames
    # Read and let go of: packed again.
    assert held(run) < before / 10


def test_a_reader_part_way_through_when_the_run_ends_gets_the_rest():
    frames = streamed(10)

    async def slow_reader() -> list[str]:
        run = running(frames[:9])
        got = []
        async for frame in run.frames_from(0):
            got.append(frame)
            if len(got) == 5:
                run.add_frame(frames[9])
                run.end(RunStatus.FINISHED)
        assert run._packed is not None, "the last reader left, so it packs"
        return got

    assert asyncio.run(slow_reader()) == frames


def test_two_readers_of_an_ended_run_do_not_disturb_each_other():
    frames = streamed(10)

    async def both() -> tuple[list[str], list[str]]:
        run = running(frames)
        run.end(RunStatus.FINISHED)
        slow = run.frames_from(0)
        first = [await anext(slow)]
        quick = await read(run)
        return first + [frame async for frame in slow], quick

    assert asyncio.run(both()) == (frames, frames)


def test_a_reader_that_leaves_early_lets_the_run_pack():
    async def leave() -> Run:
        run = running(streamed(10))
        run.end(RunStatus.FINISHED)
        reader = run.frames_from(0)
        await anext(reader)
        assert run._packed is None
        await reader.aclose()
        return run

    assert asyncio.run(leave())._packed is not None


def test_an_erased_run_keeps_nothing_even_for_its_reader():
    async def erase() -> tuple[Run, list[str]]:
        runs = RunRegistry()
        run = runs.reserve(KEY)
        runs.begin(KEY, run.id)
        for frame in streamed(10):
            run.add_frame(frame)
        run.end(RunStatus.FINISHED)
        reader = run.frames_from(0)
        await anext(reader)
        runs.stop_all_of("app", "ada")
        return run, [frame async for frame in reader]

    run, rest = asyncio.run(erase())
    assert rest == [] and run.frames == [] and run._packed is None


def test_a_run_says_what_it_came_to(caplog: pytest.LogCaptureFixture):
    run = running(streamed(100))
    with caplog.at_level(logging.INFO, logger="harness.runs.registry"):
        run.end(RunStatus.FINISHED)
    assert "run ended: finished, 100 frames" in caplog.text and "packed" in caplog.text
