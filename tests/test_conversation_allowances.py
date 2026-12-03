"""Answers scoped to one conversation: between allowing a call once and always.

The policy alone, as rules: a product stores what the person allowed in this conversation
and hands it in with the turn's settings.
"""

from harness.approval import Action, Allowance, ApprovalSettings, Policy
from harness.approval.policy import SENDS_REASON

POLICY = Policy(read_only={"agent": frozenset({"lookup"})}, trusted_hints=frozenset())
NO_HINTS: dict[str, frozenset[str]] = {}

# A write the classifier would rate, and a send the policy always asks about.
UPDATE = Action(key="CALENDAR_UPDATE_EVENT", account="work")
SEND = Action(key="GMAIL_SEND_EMAIL", account="work")


def _decide(actions: list[Action], settings: ApprovalSettings) -> str:
    return POLICY.decide(actions, NO_HINTS, settings).kind


def test_by_default_nothing_is_allowed_here_and_nothing_changes():
    settings = ApprovalSettings()
    assert settings.allowed_here == frozenset() and settings.here_covers_always_ask is False
    assert _decide([UPDATE], settings) == "classify"
    assert _decide([SEND], settings) == "ask"


def test_an_allowance_here_skips_the_question():
    settings = ApprovalSettings(allowed_here=frozenset({Allowance("CALENDAR_UPDATE_EVENT", "work")}))
    assert _decide([UPDATE], settings) == "run"
    assert POLICY.allowed_by_person([UPDATE], NO_HINTS, settings)


def test_it_never_covers_another_tool_or_another_account():
    settings = ApprovalSettings(allowed_here=frozenset({Allowance("CALENDAR_UPDATE_EVENT", "work")}))
    assert _decide([Action(key="CALENDAR_DELETE_EVENT", account="work")], settings) == "ask"
    assert _decide([Action(key="CALENDAR_CREATE_EVENT", account="work")], settings) == "classify"
    assert _decide([Action(key="CALENDAR_UPDATE_EVENT", account="home")], settings) == "classify"
    # Granted for a call with no account, it doesn't cover one that names an account.
    unscoped = ApprovalSettings(allowed_here=frozenset({Allowance("CALENDAR_UPDATE_EVENT")}))
    assert _decide([UPDATE], unscoped) == "classify"
    assert _decide([Action(key="CALENDAR_UPDATE_EVENT")], unscoped) == "run"


def test_every_action_of_a_call_must_be_allowed():
    settings = ApprovalSettings(allowed_here=frozenset({Allowance("CALENDAR_UPDATE_EVENT", "work")}))
    assert _decide([UPDATE, Action(key="CALENDAR_CREATE_EVENT", account="work")], settings) == "classify"
    assert _decide([], settings) == "run"  # nothing to ask about, as before


def test_an_unreadable_action_is_never_covered():
    settings = ApprovalSettings(allowed_here=frozenset({Allowance("CALENDAR_UPDATE_EVENT", "work")}))
    unreadable = Action(key="CALENDAR_UPDATE_EVENT", account="work", readable=False)
    assert _decide([unreadable], settings) == "ask"


def test_always_ask_actions_follow_the_products_setting():
    allowance = frozenset({Allowance("GMAIL_SEND_EMAIL", "work")})
    off = ApprovalSettings(allowed_here=allowance)
    assert POLICY.decide([SEND], NO_HINTS, off).reason == SENDS_REASON
    on = ApprovalSettings(allowed_here=allowance, here_covers_always_ask=True)
    assert _decide([SEND], on) == "run"
    # A destructive hint from the app counts as always asking too.
    hinted = Action(key="NOTES_TIDY", account="work")
    here = ApprovalSettings(allowed_here=frozenset({Allowance("NOTES_TIDY", "work")}))
    assert POLICY.decide([hinted], {"NOTES_TIDY": frozenset({"destructiveHint"})}, here).kind == "ask"


def test_with_each_mode():
    allowance = frozenset({Allowance("CALENDAR_UPDATE_EVENT", "work")})
    assert _decide([UPDATE], ApprovalSettings(mode="strict", allowed_here=allowance)) == "run"
    assert _decide([UPDATE], ApprovalSettings(mode="strict")) == "ask"
    assert _decide([SEND], ApprovalSettings(mode="off")) == "run"


def test_always_allowed_still_covers_everything_it_did():
    settings = ApprovalSettings(allowed=frozenset({"GMAIL_SEND_EMAIL"}))
    assert _decide([SEND], settings) == "run"
    assert POLICY.allowed_by_person([SEND], NO_HINTS, settings)
