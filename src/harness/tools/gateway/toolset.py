"""The gateway's own place in the request: the catalog, ``find_tools`` and ``call_tool``.

It goes last in the agent's tools. ADK resolves every toolset's tools, then lets each add
to the request in the agent's order, so by the time this one does, the step's deferred
tools are known and every other declaration is in. On a step with none it adds nothing,
so a turn without large servers sees no change.

A loaded tool is listed, so ADK can run it, but never declared: its declaration is taken
out of the request, and calls of it go through ``call_tool`` (``dispatch.py``). The tools
list so stays the same through a load, and a provider's cached prefix with it.

That holds until a call is lost. Models call a loaded tool by its own name now and then, and
some providers don't pass on a call of a tool the request doesn't declare: the reply comes
empty (``replies/empty_reply.py``) or with the call written out as text
(``replies/written_call.py``), and asking again gets the same. So from the run's first such
reply the loaded tools are declared, for the rest of the run. That starts the provider's
cache over once, where the turn would have failed.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Optional

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models import LlmRequest
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from ... import run_state
from ...replies import empty_reply, written_call
from ..described import DescribedTool
from .catalog import catalog_text
from .declarations import schema_of
from .deferred import DeferredTools, loaded_names, with_loaded
from .dispatch import to_dispatch
from .search import is_select, rank, select

# Tools a keyword query loads at most.
MATCHES_LIMIT = 5
_CATALOGS_KEPT = 64


def undeclare(llm_request: LlmRequest, names: set[str]) -> None:
    """These declarations taken out of the request; the tools stay runnable."""
    for declared in llm_request.config.tools or []:
        if isinstance(declared, types.Tool) and declared.function_declarations is not None:
            declared.function_declarations = [d for d in declared.function_declarations if d.name not in names]


class ToolGatewayToolset(BaseToolset):
    def __init__(self, deferred: DeferredTools) -> None:
        super().__init__()
        self._deferred = deferred
        self._find_tools = DescribedTool(self.find_tools)
        self._call_tool = DescribedTool(self.call_tool)
        self._catalogs: OrderedDict[str, tuple[dict[str, BaseTool], str]] = OrderedDict()

    async def get_tools(self, readonly_context: Optional[ReadonlyContext] = None) -> list[BaseTool]:
        # Declared in process_llm_request, only on a step with something to load.
        return []

    def _catalog_for(self, invocation_id: str, deferred: dict[str, BaseTool]) -> str:
        cached = self._catalogs.get(invocation_id)
        if cached is not None and cached[0] is deferred:
            self._catalogs.move_to_end(invocation_id)
            return cached[1]
        text = catalog_text({name: tool.description or "" for name, tool in deferred.items()})
        self._catalogs[invocation_id] = (deferred, text)
        self._catalogs.move_to_end(invocation_id)
        while len(self._catalogs) > _CATALOGS_KEPT:
            self._catalogs.popitem(last=False)
        return text

    async def process_llm_request(self, *, tool_context: ToolContext, llm_request: LlmRequest) -> None:
        deferred = self._deferred.of(tool_context.invocation_id)
        if not deferred:
            return
        llm_request.append_instructions([self._catalog_for(tool_context.invocation_id, deferred)])
        await self._find_tools.process_llm_request(tool_context=tool_context, llm_request=llm_request)
        await self._call_tool.process_llm_request(tool_context=tool_context, llm_request=llm_request)
        notes = tool_context.state.get(run_state.NOTES_SENT) or []
        lost_a_call = empty_reply.KIND in notes or written_call.KIND in notes
        undeclare(llm_request, set(deferred) - set(loaded_names(tool_context.state) if lost_a_call else ()))
        llm_request.contents = to_dispatch(llm_request.contents, deferred.keys())

    async def find_tools(self, query: str, tool_context: ToolContext) -> dict[str, Any]:
        """Loads tools from "Tools to load" so you can call them with call_tool from the next step on.

        Batch all tools you expect to need into one call; loaded tools stay available for the
        rest of the conversation. Returns each loaded tool's name, description and parameters
        (plus `not_found` or `matched_nothing` when nothing matched).

        Args:
            query: "select:<name>,<name>" for exact names, or search keywords (prefix "+" for required words, e.g. "+calendar event").
        """
        deferred = self._deferred.of(tool_context.invocation_id)
        catalog = {name: tool.description or "" for name, tool in deferred.items()}
        if is_select(query):
            selected = select(query, catalog)
            names, not_found = list(selected.found), list(selected.not_found)
        else:
            names, not_found = list(rank(query, catalog, MATCHES_LIMIT)), []
        if names:
            with_loaded(tool_context.state, names)
        result: dict[str, Any] = {"loaded": [schema_of(deferred[name]) for name in names]}
        if not_found:
            result["not_found"] = not_found
        if not names and not is_select(query):
            result["matched_nothing"] = f"No tool on the list matches {query!r}. Try other words, or select one by name."
        return result

    async def call_tool(self, name: str, arguments: dict[str, Any], tool_context: ToolContext) -> dict[str, Any]:
        """Calls a tool loaded with find_tools.

        Args:
            name: The loaded tool's exact name.
            arguments: The tool's arguments, as its parameters in find_tools's answer describe them.
        """
        return {"error": f"{name!r} isn't a loaded tool. Load it with find_tools first, then call it by its exact name."}
