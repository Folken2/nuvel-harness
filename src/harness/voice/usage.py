"""What a speech call cost, for the web app's usage ledger."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal, Optional


@dataclass(frozen=True)
class AudioUsage:
    kind: Literal["speech_to_text", "text_to_speech"]
    model: str
    cost_usd: float
    # Seconds heard for speech to text, characters spoken for text to speech.
    amount: float


UsageSink = Callable[[AudioUsage], None]


@dataclass
class UsageTally:
    """Adds up the calls one request made."""

    calls: list[AudioUsage] = field(default_factory=list)

    def __call__(self, usage: AudioUsage) -> None:
        self.calls.append(usage)

    @property
    def cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.calls)

    @property
    def amount(self) -> float:
        """Seconds or characters, for a tally of one kind. Seconds and characters don't add
        up, so a tally of both kinds is refused: read ``amount_of`` for each."""
        kinds = {call.kind for call in self.calls}
        if len(kinds) > 1:
            raise ValueError("this tally holds both kinds: read amount_of(kind) for each")
        return sum(call.amount for call in self.calls)

    def amount_of(self, kind: Literal["speech_to_text", "text_to_speech"]) -> float:
        """Seconds heard (speech to text) or characters spoken (text to speech)."""
        return sum(call.amount for call in self.calls if call.kind == kind)

    @property
    def model(self) -> Optional[str]:
        return self.calls[-1].model if self.calls else None
