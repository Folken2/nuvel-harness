"""The plan and question tools keep the rules a model needs to work without extra turns."""

from harness.tools import todo_list
from harness.tools.ask import ask_person


def test_the_plan_is_not_sent_on_its_own_but_with_the_call_that_starts_a_step():
    doc = todo_list.__doc__ or ""
    assert "Never send todo_list on its own" in doc
    assert "Put the whole list in the todos field of the call that starts a step" in doc


def test_the_model_is_told_when_not_to_plan():
    assert "Don't use it for a question" in (todo_list.__doc__ or "")


def test_the_person_isnt_asked_for_permission_to_go_on_or_whether_they_want_more():
    doc = ask_person.__doc__ or ""
    assert "for permission to take the next step" in doc
    assert "ask whether they want more" in doc
    assert "open them as you" in doc
