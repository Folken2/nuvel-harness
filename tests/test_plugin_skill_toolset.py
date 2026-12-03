"""PluginSkillToolset's guarantees (docs/tools.md, "Plugin skills"), with plugins the library loads."""

import asyncio
import json
from types import SimpleNamespace

from google.adk.models import LlmRequest
from google.adk.tools.base_tool import BaseTool

from harness.library import load_plugin
from harness.tools.skills import CommandRef, PluginSkillToolset
from harness.tools.skills.guard import ERROR_CODE, GuardedSkillTool
from harness.tools.skills.registry import PluginSkillRegistry


def _skill(name: str, description: str, body: str, metadata: str = "") -> bytes:
    return f"---\nname: {name}\ndescription: {description}\n{metadata}---\n{body}\n".encode()


def _plugin(name: str, skills: dict[str, bytes], **files: bytes):
    manifest = json.dumps({"name": name, "version": "1.0.0"}).encode()
    return load_plugin({
        "plugin.json": manifest,
        **{f"skills/{skill}/SKILL.md": text for skill, text in skills.items()},
        **files,
    })


BAKERY = _plugin(
    "bakery",
    {"pricing": _skill("pricing", "Quotes cake prices.", "Secret body: {temp:provider_key} and the price list.",
                       "metadata:\n  adk_inject_state: true\n")},
    **{"commands/order.md": b"---\ndescription: Takes an order.\n---\nAsk for the size, then the date.\n"},
)
OTHER = _plugin("other", {"pricing": _skill("pricing", "Another pricing.", "Other body.")})


class Source:
    """A plugin loader: the turn's plugins come from its state."""

    def __init__(self, plugins=(), fails: bool = False) -> None:
        self.plugins = tuple(plugins)
        self.fails = fails
        self.loads = 0

    def pinned_hashes(self, state):
        return tuple(p.content_hash for p in self.plugins) if state.get("plugins") else ()

    async def for_turn(self, state):
        self.loads += 1
        if self.fails:
            raise RuntimeError("store unreachable")
        return SimpleNamespace(loaded=self.plugins, unavailable=())


def _context(state: dict | None = None, invocation_id: str = "run-1"):
    return SimpleNamespace(invocation_id=invocation_id, state={"plugins": True} if state is None else state,
                           agent_name="assistant")


async def _step(toolset: PluginSkillToolset, context) -> tuple[list[BaseTool], LlmRequest]:
    tools = await toolset.get_tools(context)
    request = LlmRequest()
    await toolset.process_llm_request(tool_context=context, llm_request=request)
    return tools, request


def _instruction(request: LlmRequest) -> str:
    return str(request.config.system_instruction or "")


def test_a_turn_with_no_plugins_and_no_command_gets_nothing():
    toolset = PluginSkillToolset(Source([BAKERY]))

    tools, request = asyncio.run(_step(toolset, _context(state={})))

    assert tools == [] and _instruction(request) == ""


def test_only_names_and_descriptions_are_in_the_prompt():
    toolset = PluginSkillToolset(Source([BAKERY]))

    tools, request = asyncio.run(_step(toolset, _context()))

    assert tools and all(isinstance(tool, GuardedSkillTool) for tool in tools)
    assert "load_skill" in [tool.name for tool in tools]
    assert "pricing" in _instruction(request) and "Quotes cake prices." in _instruction(request)
    assert "Secret body" not in _instruction(request)


def test_a_turns_toolset_is_built_once_for_its_calls():
    source = Source([BAKERY])
    toolset = PluginSkillToolset(source)

    async def scenario():
        await _step(toolset, _context())
        await _step(toolset, _context())
        await _step(toolset, _context(invocation_id="run-2"))

    asyncio.run(scenario())

    assert source.loads == 2


def test_plugin_text_cant_read_session_state():
    [skill] = PluginSkillRegistry([BAKERY]).skills()

    assert "adk_inject_state" not in skill.frontmatter.metadata
    assert "{temp:provider_key}" in skill.instructions


def test_with_two_skills_of_one_name_the_first_plugin_keeps_it():
    registry = PluginSkillRegistry([BAKERY, OTHER])

    assert [(s.name, s.description) for s in registry.skills()] == [("pricing", "Quotes cake prices.")]


def test_a_skill_tool_that_raises_is_answered_as_a_skill_error():
    class Broken(BaseTool):
        async def run_async(self, *, args, tool_context):
            raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad byte")

    answer = asyncio.run(GuardedSkillTool(Broken(name="load_skill_resource", description="")).run_async(
        args={}, tool_context=None))

    assert answer["error_code"] == ERROR_CODE
    assert answer["error"].startswith("load_skill_resource failed: UnicodeDecodeError")


def test_a_cancellation_still_goes_through():
    class Stopped(BaseTool):
        async def run_async(self, *, args, tool_context):
            raise asyncio.CancelledError

    async def scenario():
        await GuardedSkillTool(Stopped(name="run_skill_script", description="")).run_async(args={}, tool_context=None)

    try:
        asyncio.run(scenario())
    except asyncio.CancelledError:
        return
    raise AssertionError("the cancellation was swallowed")


def test_building_the_skills_can_fail_without_failing_the_turn():
    tools, request = asyncio.run(_step(PluginSkillToolset(Source([BAKERY], fails=True)), _context()))

    assert tools == [] and _instruction(request) == ""


def test_a_slash_command_is_loaded_before_the_first_call():
    command = CommandRef(source="plugin", name="order", plugin="bakery", kind="command")
    toolset = PluginSkillToolset(Source([BAKERY]), read_command=lambda state: command)

    tools, request = asyncio.run(_step(toolset, _context()))

    instruction = _instruction(request)
    assert "The person ran the command /order" in instruction
    assert "Ask for the size, then the date." in instruction
    assert tools


def test_a_persons_own_command_needs_no_plugin():
    command = CommandRef(source="own", name="standup", instructions="List what changed since yesterday.")
    toolset = PluginSkillToolset(Source(), read_command=lambda state: command)

    _, request = asyncio.run(_step(toolset, _context(state={})))

    assert "List what changed since yesterday." in _instruction(request)


def test_a_command_whose_plugin_didnt_load_runs_as_an_ordinary_message():
    command = CommandRef(source="plugin", name="order", plugin="missing", kind="command")
    toolset = PluginSkillToolset(Source([BAKERY]), read_command=lambda state: command)

    tools, request = asyncio.run(_step(toolset, _context()))

    assert "/order" not in _instruction(request)
    assert "pricing" in _instruction(request)
