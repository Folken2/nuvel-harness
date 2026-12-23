"""An ended run's frames as compressed bytes, and back.

A streamed fragment is mostly the event's envelope around a few characters, so a long
reply's frames are nearly the same text thousands of times: they pack to a few percent.
Nothing is left out, so a reader that was part-way through, or that starts again from any
index, gets exactly what it would have.
"""

from __future__ import annotations

import json
import zlib

# The fastest level: frames this alike pack well at any, and the event loop waits for it.
_LEVEL = 1


def frame_bytes(frames: list[str]) -> int:
    """What the frames come to as sent."""
    return sum(len(frame.encode("utf-8", "surrogatepass")) for frame in frames)


def pack_frames(frames: list[str]) -> bytes:
    return zlib.compress(json.dumps(frames).encode("ascii"), _LEVEL)


def unpack_frames(packed: bytes) -> list[str]:
    return json.loads(zlib.decompress(packed))
