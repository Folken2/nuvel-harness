"""A skill's own files outside ``references/``, ``assets/`` and ``scripts/`` reach the
model: ADK serves only those three folders, so a skill that keeps its notes in
``reference/`` or beside its SKILL.md has them served under a name ADK accepts, and its
text cites that name."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from google.adk.skills import Frontmatter, Resources, Skill

from harness.tools.skills.registry import plugin_skills


@dataclass
class _Layout:
    skill_dirs: tuple[str, ...] = ("skills",)
    command_dirs: tuple[str, ...] = ()
    agent_dirs: tuple[str, ...] = ()
    hooks: Any = None


@dataclass
class _Plugin:
    skills: list[Skill]
    files: dict[str, bytes]
    content_hash: str = "h"
    name: str = "bakery"
    manifest: _Layout = field(default_factory=_Layout)
    components: Any = None


INSTRUCTIONS = (
    "Read reference/pricing.md before quoting, and the form in ./reference/forms/order.md.\n"
    "Checklist: [checklist](checklist.md). The logo is reference/logo.png.\n"
    "Shared policy: ../../policies/refunds.md. Not a file: reference/missing.md.\n"
    "More forms in [reference/forms/](reference/forms/).\n"
)


def _plugin(own: Resources | None = None) -> _Plugin:
    skill = Skill(
        frontmatter=Frontmatter(name="quote", description="Quote an order."),
        instructions=INSTRUCTIONS,
        resources=own or Resources(),
    )
    files = {
        "skills/quote/SKILL.md": b"---\nname: quote\n---\n" + INSTRUCTIONS.encode(),
        "skills/quote/reference/pricing.md": b"# Pricing\n",
        "skills/quote/reference/forms/order.md": b"# Order form\n",
        "skills/quote/reference/logo.png": b"\x89PNG\r\n\x1a\n\xff",
        "skills/quote/checklist.md": b"- [ ] dates\n",
        "skills/quote/references/tone.md": b"# Tone\n",
        "policies/refunds.md": b"# Refunds\n",
    }
    return _Plugin(skills=[skill], files=files)


def test_a_skill_own_folder_is_served_and_cited_by_its_served_name() -> None:
    (skill,) = plugin_skills(_plugin())

    assert skill.resources.get_asset("reference/pricing.md") == "# Pricing\n"
    assert skill.resources.get_asset("reference/forms/order.md") == "# Order form\n"
    assert skill.resources.get_asset("reference/logo.png") == b"\x89PNG\r\n\x1a\n\xff"
    assert skill.resources.get_reference("checklist.md") == "- [ ] dates\n"
    assert "Read assets/reference/pricing.md before quoting" in skill.instructions
    assert "the form in assets/reference/forms/order.md." in skill.instructions
    assert "[checklist](references/checklist.md)" in skill.instructions
    assert "The logo is assets/reference/logo.png." in skill.instructions
    assert "More forms in [assets/reference/forms/](assets/reference/forms/)." in skill.instructions


def test_shared_files_and_unknown_paths_keep_their_old_handling() -> None:
    (skill,) = plugin_skills(_plugin())

    assert "Shared policy: assets/policies/refunds.md." in skill.instructions
    assert "Not a file: reference/missing.md." in skill.instructions
    assert "SKILL.md" not in skill.resources.references


def test_the_skill_own_resources_win_over_a_file_of_the_same_served_name() -> None:
    own = Resources(references={"checklist.md": "as loaded"}, assets={"reference/pricing.md": "as loaded"})
    (skill,) = plugin_skills(_plugin(own))

    assert skill.resources.get_reference("checklist.md") == "as loaded"
    assert skill.resources.get_asset("reference/pricing.md") == "as loaded"


def test_a_word_that_names_a_folder_stays_prose() -> None:
    plugin = _plugin()
    plugin.files["skills/quote/examples/cake.md"] = b"# Cake\n"
    plugin.skills[0] = plugin.skills[0].model_copy(
        update={"instructions": "Write examples like examples/cake.md, or see examples/."}
    )
    (skill,) = plugin_skills(plugin)

    assert skill.instructions == "Write examples like assets/examples/cake.md, or see assets/examples/."
