"""The answer to a call of a deferred tool that isn't in this step's tools.

ADK finds no tool by that name, lets the before-tool callbacks answer first, and would
otherwise reply with every tool name it has. This says what to do instead, and comes
before the approval gate, so nobody is asked about a call that can't run.

A model that calls a tool on the list without loading it first has said which tool it
wants, so the call loads it: the answer carries the tool's parameters, and the next step
makes the call for real through ``call_tool``. Sending the model to ``find_tools`` instead would cost one step for the load and
another for the call, each a model round trip the person waits for. The call itself
never runs here: its arguments were written without the tool's parameters in sight.
"""

from __future__ import annotations

from typing import Any, Optional

from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from .declarations import schema_of
from .deferred import DeferredTools, loaded_names, with_loaded

# Both answers carry it: the call didn't run, and the tool can be called from the next step.
NOT_LOADED_YET = "not_loaded_yet"


def not_loaded_answer(deferred: DeferredTools, tool: BaseTool, tool_context: ToolContext) -> Optional[dict[str, Any]]:
    """None unless the call is to a deferred tool this step doesn't have."""
    held = deferred.of(tool_context.invocation_id).get(tool.name)
    if held is None or held is tool:
        return None
    if tool.name in loaded_names(tool_context.state):
        return {"status": NOT_LOADED_YET, "note": f"{tool.name} is loaded now. Call it again."}
    with_loaded(tool_context.state, [tool.name])
    return {
        "status": NOT_LOADED_YET,
        "note": (
            f"{tool.name} wasn't loaded, so this call didn't run. It is loaded now: call it "
            "again with call_tool, with the parameters below."
        ),
        "tool": schema_of(held),
    }
