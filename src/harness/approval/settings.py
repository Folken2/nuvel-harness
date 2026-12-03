"""A turn's approval settings: the deployment's mode and what this person has allowed.

A person allows an action for good (``allowed``, by its key) or for one conversation
(``allowed_here``, by its key and the account it acts on). The default is `smart`, with
nothing allowed. Storing either, and handing them in with the turn, is the product's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

Mode = Literal["smart", "strict", "off"]
MODES: tuple[Mode, ...] = ("smart", "strict", "off")


@dataclass(frozen=True)
class Allowance:
    """An action a person allowed for the rest of one conversation: its key, and the
    account it acts on when it names one (``Action.account``). It covers that action on
    that account only: never another action, another account, or, granted where no
    account was named, a call that names one."""

    key: str
    account: Optional[str] = None


@dataclass(frozen=True)
class ApprovalSettings:
    # smart: ask for what has effects, and the classifier rates what isn't clear.
    # strict: ask for everything that isn't plainly read only. off: never ask.
    mode: Mode = "smart"
    allowed: frozenset[str] = frozenset()
    # Allowed in this conversation only. A background task reads its conversation's.
    allowed_here: frozenset[Allowance] = frozenset()
    # Whether an allowance here also covers an action the policy always asks about
    # (one that sends, deletes or pays). Off: those ask every time in a conversation.
    here_covers_always_ask: bool = False

