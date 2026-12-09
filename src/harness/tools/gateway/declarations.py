"""A tool's declaration as the model gets it, and what it costs in tokens.

The declaration is read directly from ``tool._get_declaration()`` (the same declaration
ADK puts into a request). Tokens are estimated from its JSON at four characters per token
(the same rule ``context/old_results.py`` uses): a maker's own tokenizer counts somewhat
differently, so the figure is for comparing toolsets with a threshold, not for billing.
"""

from __future__ import annotations

import json
from typing import Any

from google.adk.tools.base_tool import BaseTool
from google.genai import types

from ...once_per_object import OncePerObject


def declaration_of(tool: BaseTool) -> types.FunctionDeclaration | None:
    return tool._get_declaration()


def schema_of(tool: BaseTool) -> dict[str, Any]:
    """Name, description and parameters, as JSON the model can read back."""
    declaration = declaration_of(tool)
    if declaration is None:
        return {"name": tool.name, "description": tool.description or ""}
    parameters: Any = declaration.parameters_json_schema
    if parameters is None and declaration.parameters is not None:
        parameters = declaration.parameters.model_dump(mode="json", exclude_none=True)
    schema: dict[str, Any] = {"name": tool.name, "description": declaration.description or ""}
    if parameters is not None:
        schema["parameters"] = parameters
    return schema


_tokens_of: OncePerObject[BaseTool, int] = OncePerObject(
    lambda tool: len(json.dumps(schema_of(tool))) // 4,
    lambda tool: (tool.name, tool.description),
)


def tokens_of(tool: BaseTool) -> int:
    return _tokens_of(tool)
