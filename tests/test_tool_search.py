"""What a keyword search of the tool catalog loads: the rules of tools/gateway/search.py
one at a time, then the whole ranking on a labelled set, against plain word counting."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from harness.tools.gateway.search import rank
from tool_search_cases import CASES, CATALOG

Rank = Callable[[str, Mapping[str, str], int], tuple[str, ...]]


def _short(names: tuple[str, ...]) -> list[str]:
    return [name.split("__")[1] for name in names]


# --- the rules -----------------------------------------------------------------------------


def test_a_name_is_read_as_its_words_however_it_is_written():
    catalog = {
        "mcp_a__create_event": "",
        "mcp_b__createEvent": "",
        "mcp_c__CALENDAR_CREATE_EVENT": "",
        "mcp_d__recreate_eventually": "",
    }
    found = rank("create event", catalog, limit=5)
    # The three ways servers write a name are the same two words. A word inside a longer
    # one counts too, for less: that tool comes after them.
    assert set(found[:3]) == {"mcp_a__create_event", "mcp_b__createEvent", "mcp_c__CALENDAR_CREATE_EVENT"}
    assert found[3:] == ("mcp_d__recreate_eventually",)
    # A name run together still has its words inside it.
    assert rank("calendar", {"mcp_e__TEAMCALENDAR_LIST": "", "mcp_e__other": ""}, limit=5) == ("mcp_e__TEAMCALENDAR_LIST",)


def test_a_plural_or_a_verbs_ending_does_not_keep_a_word_from_matching():
    assert rank("events", CATALOG, limit=1) == ("mcp_calendar__list_events",)
    assert "mcp_calendar__create_event" in rank("events", CATALOG, limit=5)
    # "Creates an event", "Searches files": the description's verb is the query's.
    assert rank("search", {"mcp_x__lookup": "Searches files by name."}, limit=5) == ("mcp_x__lookup",)
    assert rank("entries", {"mcp_x__add_entry": "", "mcp_x__other": ""}, limit=5) == ("mcp_x__add_entry",)


def test_a_word_few_tools_have_says_more_than_one_most_have():
    # Twenty-nine tools create something; one of them is the calendar's event.
    assert _short(rank("create calendar event", CATALOG, limit=5))[0] == "create_event"
    assert _short(rank("create branch", CATALOG, limit=1)) == ["create_branch"]
    assert _short(rank("list labels of issues", CATALOG, limit=1)) == ["list_labels"]


def test_words_that_say_nothing_are_left_out_and_a_short_word_is_never_part_of_another():
    # "to" is in "history" and "inviteToChannel"; it says nothing about either.
    assert _short(rank("reply to thread", CATALOG, limit=5))[:2] == ["replyInThread", "MAILBOX_REPLY_TO_THREAD"]
    assert "getChannelHistory" not in _short(rank("reply to thread", CATALOG, limit=5))
    assert rank("to", {"mcp_x__history": "A store's history."}, limit=5) == ()
    # As a whole word it is found: asked for by itself, or marked as required, such a word
    # is searched like any other.
    assert rank("to", {"mcp_x__to_do_list": "", "mcp_x__history": ""}, limit=5) == ("mcp_x__to_do_list",)
    assert rank("+to do", {"mcp_x__to_do_list": "", "mcp_x__do_it": ""}, limit=5) == ("mcp_x__to_do_list",)
    # Beside words that say something, it adds nothing: the search is for those.
    assert rank("to send", {"mcp_x__to_do_list": "", "mcp_x__send_it": ""}, limit=5) == ("mcp_x__send_it",)


def test_only_matches_near_the_best_are_loaded():
    # One tool has both words; the nine others that list something, or mention a payment,
    # are not loaded beside it. Each would be declared at every later model call.
    assert _short(rank("refund payment", CATALOG, limit=5)) == ["refund_payment"]
    assert _short(rank("user profile", CATALOG, limit=5)) == ["getUserProfile"]
    # Where nothing stands out, as many as asked for are loaded.
    assert len(rank("invoices", CATALOG, limit=5)) == 5 and len(rank("invoices", CATALOG, limit=3)) == 3


def test_a_required_word_is_in_every_match():
    found = rank("+calendar events", CATALOG, limit=5)
    assert found and all("calendar" in name or "calendar" in CATALOG[name].lower() for name in found)
    assert rank("+nowhere events", CATALOG, limit=5) == ()
    assert rank("", CATALOG, limit=5) == () and rank("+", CATALOG, limit=5) == ()
    assert rank("zebra crossing", CATALOG, limit=5) == ()


def test_the_same_search_always_loads_the_same_tools_in_the_same_order():
    backwards = dict(reversed(list(CATALOG.items())))
    for query, _ in CASES:
        assert rank(query, CATALOG, limit=5) == rank(query, backwards, limit=5)


# --- the whole ranking ---------------------------------------------------------------------


def counting(query: str, catalog: Mapping[str, str], limit: int) -> tuple[str, ...]:
    """Plain word counting, what the ranking is measured against: 3 for a word found
    anywhere in the name, 1 in the description, the best ``limit`` loaded."""
    terms = [term.lower() for term in query.split() if term.strip("+")]
    required = [term[1:] for term in terms if term.startswith("+")]
    words = [term.lstrip("+") for term in terms]
    scored = []
    for name, description in catalog.items():
        lowered, text = name.lower(), description.lower()
        if any(word not in lowered and word not in text for word in required):
            continue
        score = sum(3 if word in lowered else 1 if word in text else 0 for word in words)
        if score > 0:
            scored.append((-score, name))
    return tuple(name for _, name in sorted(scored)[:limit])


def _measured(ranking: Rank) -> tuple[int, int, int]:
    """Over the labelled searches: how many loaded a tool that answers them, how many put
    one first, and how many tools were loaded in all."""
    found = first = loaded = 0
    for query, wanted in CASES:
        got = ranking(query, CATALOG, 5)
        loaded += len(got)
        found += any(name in got for name in wanted)
        first += bool(got) and got[0] in wanted
    return found, first, loaded


def test_the_labelled_set_is_what_it_says():
    assert len(CATALOG) == 134 and len(CASES) == 50
    assert all(name in CATALOG for _, wanted in CASES for name in wanted)


def test_the_ranking_finds_more_and_loads_less_than_counting_words():
    found, first, loaded = _measured(rank)
    counted = _measured(counting)
    assert counted == (47, 42, 226)
    # A tool that answers the search is loaded in 49 of 50, first in 45, and 175 tools
    # are loaded where counting loads 226: each one not loaded is a declaration the
    # conversation doesn't carry from then on.
    assert found >= 49 and first >= 45 and loaded <= 175
    # The one it misses needs a synonym ("schedule a meeting" for creating an event),
    # which no word match finds: the model searches again with the catalog's own words.
    missed = [query for query, wanted in CASES if not any(name in rank(query, CATALOG, 5) for name in wanted)]
    assert missed == ["schedule a meeting"]
