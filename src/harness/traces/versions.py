"""The versions a run works with: its prompts, each skill, each tool's description.

A version is its content's hash, so nobody has to remember to raise a number, and a
change undone is the old version again. A store numbers them for people to read.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Optional

from google.adk.agents import BaseAgent, LlmAgent
from google.adk.agents.invocation_context import InvocationContext

from ..tools.plugin_source import Plugin
from ..tools.skills.toolset import PluginSkillToolset

HASH_CHARS = 16


@dataclass(frozen=True)
class Version:
    # "prompt", "skill", "tool", or a kind of the product's.
    kind: str
    name: str
    hash: str
    # What it says, where that is the product's own to keep.
    content: Optional[str] = None

    @property
    def key(self) -> str:
        return f"{self.kind}:{self.name}"


def digest(content: str) -> str:
    return _short(hashlib.sha256(content.encode("utf-8")))


def _short(summed: hashlib._Hash) -> str:
    return summed.hexdigest()[:HASH_CHARS]


_skills: dict[str, tuple[Version, ...]] = {}


def skill_versions(plugins: Iterable[Plugin]) -> list[Version]:
    """Each plugin's skills, as ``<plugin>:<skill>``. A skill's files are its version; one
    whose folder has another name changes with its plugin."""
    return [version for plugin in plugins for version in _skills_of(plugin)]


def _skills_of(plugin: Plugin) -> tuple[Version, ...]:
    cached = _skills.get(plugin.content_hash)
    if cached is not None:
        return cached
    found = []
    for skill in plugin.skills:
        name = skill.frontmatter.name
        files = {path: data for path, data in plugin.files.items() if f"/{name}/" in f"/{path}"}
        summed = hashlib.sha256()
        for path in sorted(files):
            summed.update(f"{path}\0{len(files[path])}\0".encode("utf-8") + files[path])
        version = _short(summed) if files else plugin.content_hash[:HASH_CHARS]
        found.append(Version("skill", f"{plugin.name}:{name}", version))
    if len(_skills) >= 256:
        _skills.clear()
    _skills[plugin.content_hash] = tuple(found)
    return _skills[plugin.content_hash]


def tool_versions(definitions: Any) -> list[Version]:
    """Each tool a model call offered, from its span's ``gen_ai.tool.definitions``."""
    return [
        Version("tool", tool["name"], digest(json.dumps(tool, sort_keys=True)))
        for tool in (definitions if isinstance(definitions, list) else [])
        if isinstance(tool, Mapping) and isinstance(tool.get("name"), str)
    ]


async def versions_of_agent(context: InvocationContext) -> list[Version]:
    """The instructions of the agent and those under it, and the skills of the plugins the
    turn has. An instruction a function writes isn't known here: a product whose
    instruction is one says its version itself (``TraceOptions.versions``)."""
    found: list[Version] = []
    pending: list[BaseAgent] = [context.agent.root_agent]
    while pending:
        agent = pending.pop()
        pending += agent.sub_agents
        if not isinstance(agent, LlmAgent):
            continue
        prompt = "\n\n".join(text for text in (agent.static_instruction, agent.instruction) if text and isinstance(text, str))
        if prompt:
            found.append(Version("prompt", agent.name, digest(prompt), prompt))
        for tool in agent.tools:
            if isinstance(tool, PluginSkillToolset):
                found += skill_versions((await tool.source.for_turn(context.session.state)).loaded)
    return found
