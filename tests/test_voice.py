"""The voice package's guarantees (docs/voice.md): ClipSTT and SentenceTTS with fake providers."""

import asyncio
import struct
from collections.abc import AsyncIterator
from dataclasses import dataclass

import pytest
from google.adk.live import (
    AgentSpokenOutput,
    AudioChunk,
    PartialTranscript,
    UserSpeechStarted,
    UserTurnFinished,
)
from google.genai import types

from harness.voice import ClipSTT, EndpointSettings, SentenceTTS, UsageTally, speakable

RATE = 16_000
FRAME = RATE * 20 // 1000 * 2  # one 20 ms frame of 16-bit mono


def _silence(ms: int) -> bytes:
    return b"\x00\x00" * (RATE * ms // 1000)


def _speech(ms: int) -> bytes:
    # A loud square wave: well over any noise floor.
    samples = [12_000 if i % 20 < 10 else -12_000 for i in range(RATE * ms // 1000)]
    return struct.pack(f"<{len(samples)}h", *samples)


async def _frames(audio: bytes, mime_type: str = f"audio/pcm;rate={RATE}") -> AsyncIterator[types.Blob]:
    for start in range(0, len(audio), FRAME):
        yield types.Blob(data=audio[start:start + FRAME], mime_type=mime_type)


@dataclass
class Heard:
    text: str
    cost_usd: float
    seconds: float


class Transcriber:
    def __init__(self, text: str = "hello there") -> None:
        self.text = text
        self.clips: list[bytes] = []

    async def __call__(self, wav: bytes, *, key: str, model: str, language: str | None) -> Heard:
        self.clips.append(wav)
        return Heard(self.text, 0.001, 1.5)


async def _collect(stream) -> list:
    return [event async for event in stream]


# --- speech to text ----------------------------------------------------------------


def test_without_endpointing_each_stream_is_one_utterance_and_its_cost_is_reported():
    transcribe, tally = Transcriber(), UsageTally()
    stt = ClipSTT(key="k", model="stt-model", transcribe=transcribe,
                  partial_every_seconds=None, on_usage=tally)

    events = asyncio.run(_collect(stt(_frames(_speech(400)))))

    assert [type(event) for event in events] == [UserSpeechStarted, UserTurnFinished]
    assert events[-1].text == "hello there"
    assert len(transcribe.clips) == 1 and transcribe.clips[0][:4] == b"RIFF"
    [usage] = tally.calls
    assert (usage.kind, usage.model, usage.cost_usd, usage.amount) == ("speech_to_text", "stt-model", 0.001, 1.5)


def test_a_clip_under_a_fifth_of_a_second_is_never_sent():
    transcribe = Transcriber()
    stt = ClipSTT(key="k", model="m", transcribe=transcribe, partial_every_seconds=None)

    events = asyncio.run(_collect(stt(_frames(_speech(100)))))

    assert [type(event) for event in events] == [UserSpeechStarted]
    assert transcribe.clips == []


def test_an_empty_transcript_yields_no_turn():
    stt = ClipSTT(key="k", model="m", transcribe=Transcriber(text=""), partial_every_seconds=None)

    events = asyncio.run(_collect(stt(_frames(_speech(400)))))

    assert [type(event) for event in events] == [UserSpeechStarted]


def test_endpointing_finds_an_utterance_between_silences_and_keeps_the_preroll():
    transcribe = Transcriber()
    stt = ClipSTT(key="k", model="m", transcribe=transcribe, partial_every_seconds=None,
                  endpoint=EndpointSettings(start_ms=100, end_ms=300))
    audio = _silence(600) + _speech(500) + _silence(600)

    events = asyncio.run(_collect(stt(_frames(audio))))

    assert [type(event) for event in events] == [UserSpeechStarted, UserTurnFinished]
    # The clip holds the speech and up to 500 ms from before it was detected.
    clip_seconds = (len(transcribe.clips[0]) - 44) / 2 / RATE
    assert 0.5 <= clip_seconds <= 0.5 + 0.5 + 0.3 + 0.05


def test_silence_alone_sends_nothing():
    transcribe = Transcriber()
    stt = ClipSTT(key="k", model="m", transcribe=transcribe, endpoint=EndpointSettings())

    assert asyncio.run(_collect(stt(_frames(_silence(2_000))))) == []
    assert transcribe.clips == []


def test_the_rate_is_read_from_the_blob_mime_type():
    transcribe = Transcriber()
    stt = ClipSTT(key="k", model="m", transcribe=transcribe, partial_every_seconds=None)

    asyncio.run(_collect(stt(_frames(_speech(400), mime_type="audio/pcm;rate=24000"))))

    # WAV header: the sample rate is the little-endian int at byte 24.
    assert struct.unpack("<I", transcribe.clips[0][24:28])[0] == 24_000


def test_captions_come_while_someone_speaks():
    class Slowish(Transcriber):
        async def __call__(self, wav, **kwargs):
            await asyncio.sleep(0)
            return await super().__call__(wav, **kwargs)

    async def paced(audio: bytes) -> AsyncIterator[types.Blob]:
        async for blob in _frames(audio):
            yield blob
            await asyncio.sleep(0)

    transcribe = Slowish()
    stt = ClipSTT(key="k", model="m", transcribe=transcribe, partial_every_seconds=0.2)

    events = asyncio.run(_collect(stt(paced(_speech(1_000)))))

    assert any(isinstance(event, PartialTranscript) for event in events)
    assert isinstance(events[-1], UserTurnFinished)


def test_a_failed_caption_is_dropped_not_raised():
    class FailsWhileSpeaking(Transcriber):
        async def __call__(self, wav, **kwargs):
            if len(self.clips) == 0:
                self.clips.append(wav)
                raise RuntimeError("provider hiccup")
            return await super().__call__(wav, **kwargs)

    async def paced(audio: bytes) -> AsyncIterator[types.Blob]:
        async for blob in _frames(audio):
            yield blob
            await asyncio.sleep(0)

    stt = ClipSTT(key="k", model="m", transcribe=FailsWhileSpeaking(), partial_every_seconds=0.2)

    events = asyncio.run(_collect(stt(paced(_speech(1_000)))))

    assert isinstance(events[-1], UserTurnFinished)


# --- text to speech ----------------------------------------------------------------


class Speaker:
    def __init__(self, fail_on: str | None = None) -> None:
        self.said: list[str] = []
        self.fail_on = fail_on

    async def __call__(self, words: str, *, key: str, model: str, voice: str) -> AsyncIterator[bytes]:
        self.said.append(words)
        yield b"a"
        if self.fail_on and self.fail_on in words:
            raise RuntimeError("provider refused")
        yield b"b"


async def _text(*deltas: str) -> AsyncIterator[str]:
    for delta in deltas:
        yield delta


def _tts(speak: Speaker, tally: UsageTally | None = None, price: float | None = 0.00002) -> SentenceTTS:
    async def price_per_char(model: str, *, key: str) -> float | None:
        return price

    return SentenceTTS(key="k", model="tts-model", voice="v", speak=speak, price_per_char=price_per_char,
                       mime_type="audio/pcm;rate=24000", on_usage=tally)


def test_a_reply_is_spoken_sentence_by_sentence_in_order():
    speak, tally = Speaker(), UsageTally()
    first = "The forecast for tomorrow is sunny. "
    second = "Expect a light breeze in the afternoon."

    events = asyncio.run(_collect(_tts(speak, tally)(_text(first[:10], first[10:], second), cancel=asyncio.Event())))

    kinds = [type(event) for event in events]
    assert kinds == [AudioChunk, AudioChunk, AgentSpokenOutput, AudioChunk, AudioChunk, AgentSpokenOutput]
    assert events[2].text == first and events[5].text == second
    assert events[0].blob.mime_type == "audio/pcm;rate=24000"
    assert speak.said == [first.strip(), second]
    assert [call.kind for call in tally.calls] == ["text_to_speech", "text_to_speech"]
    assert tally.calls[0].amount == len(first.strip())
    assert tally.calls[0].cost_usd == pytest.approx(0.00002 * len(first.strip()))


def test_only_words_are_spoken():
    speak = Speaker()
    reply = "## Results\n\nSee [the report](https://example.test/r) for **details**.\n```\nprint(1)\n```\n"

    asyncio.run(_collect(_tts(speak)(_text(reply), cancel=asyncio.Event())))

    assert "".join(speak.said) == "Results\nSee the report for details."
    assert speakable.speakable("- item one\n> quoted https://example.test") == "item one\nquoted"


def test_a_sentence_with_nothing_to_say_is_skipped():
    speak = Speaker()

    events = asyncio.run(_collect(_tts(speak)(_text("```\ncode only\n```"), cancel=asyncio.Event())))

    assert events == [] and speak.said == []


def test_an_unknown_price_is_recorded_as_zero_cost():
    tally = UsageTally()

    asyncio.run(_collect(_tts(Speaker(), tally, price=None)(_text("Hello from the other side."), cancel=asyncio.Event())))

    assert [call.cost_usd for call in tally.calls] == [0.0]


def test_a_barge_in_stops_the_output():
    cancel = asyncio.Event()

    async def scenario() -> list:
        out = []
        async for event in _tts(Speaker())(_text("A first sentence that is long enough. And a second one after it."), cancel=cancel):
            out.append(event)
            cancel.set()
        return out

    events = asyncio.run(scenario())

    assert len(events) == 1 and isinstance(events[0], AudioChunk)


def test_a_provider_error_is_raised_after_the_audio_already_sent():
    async def scenario() -> list:
        out = []
        with pytest.raises(RuntimeError, match="provider refused"):
            async for event in _tts(Speaker(fail_on="broken"))(_text("This sentence is broken somewhere."), cancel=asyncio.Event()):
                out.append(event)
        return out

    events = asyncio.run(scenario())

    assert [type(event) for event in events] == [AudioChunk]
