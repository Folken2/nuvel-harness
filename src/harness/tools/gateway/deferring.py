"""A toolset whose large servers are held back until the model loads their tools.

Its tools are grouped by server, the part of a name before ``__`` (an MCP mount's tools
are ``mcp_<server>__<tool>``; a tool with no ``__`` is a group of its own). A group whose
declarations pass the threshold in tokens is deferred, except its pinned tools (all of
them when the server itself is pinned): they leave this step's list and go in the
catalog, until the conversation loads them. Counted in tokens, not tools, since one tool
can cost thirty times another.

A loaded tool is the real tool, listed by this toolset as before, so every plugin and
ADK's own lookups (an approved call that resumes) see it as they would. Only where its
declaration goes in the request is the gateway's (``toolset.py``).

ADK keeps a toolset's tools for the whole invocation, so a load would wait for the next
turn. Like ADK's own ``SkillToolset``, whose skills load mid-turn, this one asks to be
asked at every step. It is meant to be the outermost wrapper of what it defers, since an
outer toolset would be kept for the invocation again. What it wraps is still listed once
per run, as before (an MCP server's tools are a network call), and which of those tools
are held back is worked out once with the list: counting a server costs a declaration
built per tool, which a step would otherwise pay for every tool at every model call. Only
what is returned from that list, the tools loaded so far, is chosen again at each step.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Optional

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models import LlmRequest
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext

from .declarations import tokens_of
from .deferred import DeferredTools, loaded_names

SERVER_MARK = "__"
# Runs whose listing is kept at once; past this the oldest is listed again if asked.
_RUNS_KEPT = 64


def server_of(name: str) -> str:
    return name.split(SERVER_MARK, 1)[0] if SERVER_MARK in name else name


def deferred_names(
    tools: Iterable[BaseTool],
    *,
    threshold_tokens: int,
    pinned: frozenset[str],
    tokens: Callable[[BaseTool], int] = tokens_of,
) -> set[str]:
    """The tools of servers past the threshold, pinned ones left out.

    A pinned entry is a tool's name, or a server's, which pins all its tools: a server
    that is a gateway of its own, with its own search, stays as it is.
    """
    servers: dict[str, list[BaseTool]] = defaultdict(list)
    for tool in tools:
        servers[server_of(tool.name)].append(tool)
    held: set[str] = set()
    for group in servers.values():
        if _past(group, threshold_tokens, tokens):
            held.update(
                tool.name for tool in group if tool.name not in pinned and server_of(tool.name) not in pinned
            )
    return held


def _past(group: list[BaseTool], threshold_tokens: int, tokens: Callable[[BaseTool], int]) -> bool:
    """Whether a server's tools cost more than the threshold. Counting stops once they do:
    a count is a declaration built, and a large server is past the threshold after its
    first few tools."""
    total = 0
    for tool in group:
        total += tokens(tool)
        if total > threshold_tokens:
            return True
    return False


@dataclass(frozen=True)
class _Listing:
    """What the wrapped toolset listed for a run, and which of it the run holds back."""

    always: tuple[BaseTool, ...]
    held: dict[str, BaseTool]


class DeferringToolset(BaseToolset):
    def __init__(
        self,
        inner: BaseToolset,
        deferred: DeferredTools,
        *,
        threshold_tokens: int,
        pinned: frozenset[str],
    ) -> None:
        super().__init__()
        self._inner = inner
        self._deferred = deferred
        self._threshold_tokens = threshold_tokens
        self._pinned = pinned
        # ADK's switch for keeping the tools per invocation (see SkillToolset): off.
        self._use_invocation_cache = False
        self._listed: OrderedDict[str, _Listing] = OrderedDict()

    async def _listing(self, readonly_context: ReadonlyContext) -> _Listing:
        invocation_id = readonly_context.invocation_id
        if invocation_id in self._listed:
            self._listed.move_to_end(invocation_id)
            return self._listed[invocation_id]
        tools = await self._inner.get_tools(readonly_context)
        held_names = deferred_names(tools, threshold_tokens=self._threshold_tokens, pinned=self._pinned)
        always = tuple(tool for tool in tools if tool.name not in held_names)
        held = {tool.name: tool for tool in tools if tool.name in held_names}
        listing = _Listing(always, held)
        self._listed[invocation_id] = listing
        while len(self._listed) > _RUNS_KEPT:
            self._listed.popitem(last=False)
        return listing

    def forget(self, invocation_id: str) -> None:
        """The run ended or paused: a run that goes on lists again."""
        self._listed.pop(invocation_id, None)

    async def get_tools(self, readonly_context: Optional[ReadonlyContext] = None) -> list[BaseTool]:
        if readonly_context is None:
            return await self._inner.get_tools(readonly_context)
        listing = await self._listing(readonly_context)
        self._deferred.put(readonly_context.invocation_id, id(self), listing.held)
        loaded = loaded_names(readonly_context.state)
        if not loaded or not listing.held:
            return list(listing.always)
        return [*listing.always, *(listing.held[name] for name in loaded if name in listing.held)]

    async def process_llm_request(self, *, tool_context: ToolContext, llm_request: LlmRequest) -> None:
        # What the toolset adds besides its tools (a notice in the instruction) stays.
        await self._inner.process_llm_request(tool_context=tool_context, llm_request=llm_request)

    async def close(self) -> None:
        self._listed.clear()
        await self._inner.close()
