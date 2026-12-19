"""The two ADK agents as tau-bench agents: ``adk_plain`` and ``adk_harness``.

tau-bench (https://github.com/sierra-research/tau2-bench) asks an agent for one message at
a time: a reply to the person, or a tool call that tau-bench runs itself and scores. An ADK
agent runs its own loop, so ``conversation.py`` holds each call until tau-bench brings its
result. One tau-bench message is then one step of that loop.

Both agents get tau-bench's own instruction and the domain's policy, word for word what
its reference agent (``llm_agent``) is given, so the three compare on the same prompt.

Needs tau-bench installed; see README.md beside this file.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import litellm
from google.adk.models.lite_llm import LiteLlm
from tau2.agent.base.llm_config import LLMConfigMixin
from tau2.agent.base_agent import HalfDuplexAgent, ValidAgentInputMessage
from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
from tau2.data_model.message import (
    AssistantMessage,
    Message,
    MultiToolMessage,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from tau2.environment.tool import Tool
from tau2.registry import registry

from assemblies import ASK_TOOL, Build, plain_adk, with_harness
from conversation import Call, Conversation, OutsideTool, Step, Usage

PLAIN = "adk_plain"
HARNESS = "adk_harness"


@dataclass
class AdkState:
    """What tau-bench keeps between messages. The conversation itself is ADK's session."""

    steps: list[Step] = field(default_factory=list)


def outside_tool(tool: Tool) -> OutsideTool:
    function = tool.openai_schema["function"]
    return OutsideTool(
        name=function["name"],
        description=function.get("description") or function["name"],
        parameters=function["parameters"],
    )


def tool_result(message: ToolMessage) -> dict[str, Any]:
    """A tool's answer as an ADK tool returns one: an object, read from tau-bench's text."""
    content = message.content or ""
    if message.error:
        return {"error": content}
    try:
        value = json.loads(content)
    except ValueError:
        value = content
    return value if isinstance(value, dict) else {"result": value}


def _cost(model: str, usage: Usage) -> Optional[float]:
    """LiteLLM's list price for the calls, the cached part of a prompt at its cached
    price. None when LiteLLM has no price for the model.

    A model reached through a router ("router/maker/model") is priced as the maker's when
    the router's own entry is missing.
    """
    names = [model]
    while "/" in names[-1]:
        names.append(names[-1].split("/", 1)[1])
    for name in names:
        try:
            # A model listed with no price yet is one without a price.
            if sum(litellm.cost_per_token(model=name, prompt_tokens=1000, completion_tokens=1000)) <= 0:
                continue
            sent, written = litellm.cost_per_token(
                model=name,
                prompt_tokens=usage.prompt_tokens,
                completion_tokens=usage.completion_tokens,
                cache_read_input_tokens=usage.cached_tokens,
            )
        except Exception:
            continue
        return sent + written
    return None


class AdkAgent(LLMConfigMixin, HalfDuplexAgent[AdkState]):
    """An ADK app, assembled by ``assembly``, answering tau-bench one message at a time."""

    def __init__(
        self,
        tools: list[Tool],
        domain_policy: str,
        llm: str,
        llm_args: Optional[dict] = None,
        *,
        harness: bool,
    ) -> None:
        super().__init__(tools=tools, domain_policy=domain_policy, llm=llm, llm_args=llm_args)
        self._harness = harness
        self._conversation: Optional[Conversation] = None

    @property
    def system_prompt(self) -> str:
        return SYSTEM_PROMPT.format(domain_policy=self.domain_policy, agent_instruction=AGENT_INSTRUCTION)

    def _build(self) -> Build:
        # Read here, not at construction: tau-bench sets the seed in between.
        name, arguments = self.llm, dict(self.llm_args)

        def model() -> LiteLlm:
            return LiteLlm(model=name, **arguments)

        return (with_harness if self._harness else plain_adk)(model, self.system_prompt)

    def get_init_state(self, message_history: Optional[list[Message]] = None) -> AdkState:
        opening: list[tuple[str, str]] = []
        for message in message_history or []:
            # tau-bench opens with the agent's greeting. A task that starts mid-way
            # through tool calls would need their results put into the session too.
            if isinstance(message, AssistantMessage) and not message.is_tool_call():
                opening.append(("model", message.content or ""))
            elif isinstance(message, UserMessage) and not message.is_tool_call():
                opening.append(("user", message.content or ""))
            else:
                raise NotImplementedError("A task whose history holds tool calls is not supported.")
        self._conversation = Conversation(
            self._build(),
            [outside_tool(tool) for tool in self.tools],
            opening=opening,
            ask_tool=ASK_TOOL if self._harness else None,
        )
        return AdkState()

    def generate_next_message(
        self, message: ValidAgentInputMessage, state: AdkState
    ) -> tuple[AssistantMessage, AdkState]:
        conversation = self._conversation
        if conversation is None:
            raise RuntimeError("get_init_state comes first.")
        started = time.monotonic()
        if isinstance(message, UserMessage):
            step = conversation.say(message.content or "")
        elif isinstance(message, ToolMessage):
            step = conversation.answer(message.id, tool_result(message))
        elif isinstance(message, MultiToolMessage):
            # Never asked for: calls go to tau-bench one at a time.
            raise NotImplementedError("One tool result at a time.")
        else:
            raise TypeError(f"Not a message to an agent: {type(message).__name__}")
        state.steps.append(step)
        usage = conversation.take_usage()
        reply = AssistantMessage(
            role="assistant",
            cost=_cost(self.llm, usage),
            usage={
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "cached_tokens": usage.cached_tokens,
                "model_calls": usage.model_calls,
            },
            generation_time_seconds=time.monotonic() - started,
        )
        if isinstance(step, Call):
            reply.tool_calls = [ToolCall(id=step.id, name=step.name, arguments=step.arguments)]
        else:
            # An empty reply stays empty: tau-bench counts it as the agent's error.
            reply.content = step.text or None
        return reply, state

    def stop(
        self,
        message: Optional[ValidAgentInputMessage] = None,
        state: Optional[AdkState] = None,
    ) -> None:
        if self._conversation is not None:
            self._conversation.close()


def _factory(harness: bool) -> Any:
    def create(tools: list[Tool], domain_policy: str, **kwargs: Any) -> AdkAgent:
        if kwargs.get("solo_mode"):
            raise NotImplementedError("Solo mode is not supported.")
        return AdkAgent(
            tools=tools,
            domain_policy=domain_policy,
            llm=kwargs["llm"],
            llm_args=kwargs.get("llm_args"),
            harness=harness,
        )

    return create


def register() -> None:
    """Adds both agents to tau-bench's registry, under ``PLAIN`` and ``HARNESS``."""
    known = registry.get_agents() if hasattr(registry, "get_agents") else []
    for name, harness in ((PLAIN, False), (HARNESS, True)):
        if name not in known:
            registry.register_agent_factory(_factory(harness), name)
