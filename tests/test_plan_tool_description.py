"""The plan tool's description keeps the rules a model needs to plan without extra turns."""

from harness.tools import todo_list


def test_the_plan_is_not_sent_on_its_own_but_with_the_call_that_starts_a_step():
    doc = todo_list.__doc__ or ""
    assert "Never send todo_list on its own" in doc
    assert "Put the whole list in the todos field of the call that starts a step" in doc


def test_the_model_is_told_when_not_to_plan():
    assert "Don't use it for a question" in (todo_list.__doc__ or "")
