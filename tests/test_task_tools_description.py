"""start_task's description follows what a product gives its tasks."""

from harness.tools import TaskToolLimits, task_tools
from harness.tools.described import DescribedTool
from harness.tools.tasks import start_task_description


def _limits(*, apps: bool | None = None) -> TaskToolLimits:
    base = dict(
        enabled=lambda: True,
        max_running=lambda: 3,
        max_per_turn=lambda: 3,
        wait_max_seconds=lambda: 60.0,
    )
    return TaskToolLimits(**base) if apps is None else TaskToolLimits(**base, tasks_reach_apps=apps)


def test_by_default_a_task_is_described_as_without_the_persons_apps():
    start_task, _, _ = task_tools(_limits())
    doc = start_task.__doc__ or ""
    assert "work on the person's\napps or this conversation's files: a task has neither" in doc
    assert "approval" not in doc
    assert doc == start_task_description(False)


def test_with_apps_a_task_reads_them_and_approval_comes_back_to_the_person():
    start_task, _, _ = task_tools(_limits(apps=True))
    doc = start_task.__doc__ or ""
    assert "work on the person's\napps" not in doc
    assert "A task has the person's apps: it reads from them on its own" in doc
    assert "comes back to the person for approval" in doc
    # The rest of the description, and the arguments, stay the same.
    assert "The task starts with nothing of this conversation" in doc
    assert "description: What the task is" in doc


def test_the_model_is_shown_the_description_the_limits_choose():
    for apps in (False, True):
        start_task, _, _ = task_tools(_limits(apps=apps))
        declaration = DescribedTool(start_task)._get_declaration()
        assert declaration is not None
        assert ("A task has the person's apps" in (declaration.description or "")) is apps
