"""An ADK app driven one step at a time, with its tools run by somebody else.

A benchmark such as tau-bench owns the tools: it runs each call in its own environment and
scores the calls it saw. ADK runs a tool itself, inside the agent loop. This module puts
the two together without cutting the loop: a turn is one ADK run from the person's message
to the agent's reply, as a product runs it, and each tool call in it waits for whoever
drives the conversation to bring its result.

    conversation = Conversation(build, tools)
    step = conversation.say("I want to change my flight")
    while isinstance(step, Call):
        step = conversation.answer(step.id, run_it(step.name, step.arguments))
    print(step.text)                      # a Said: the agent's reply to the person

The driver is ordinary blocking code (a benchmark's orchestrator, on its own thread). The
ADK runs live on one event loop on a thread of this module's, shared by every
conversation, so several conversations can go on at once.

Calls a model makes side by side reach the driver one after another, each as its own step.
A question the agent asks with the harness's ``ask_person`` reaches the driver as a reply,
and the next thing the driver says is that question's answer.

Nothing here knows the benchmark: its agent classes are in ``agents.py``.
"""

from __future__ import annotations

import asyncio
import json
import queue
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any, Optional, Union

from google.adk.apps import App
from google.adk.events import Event
from google.adk.runners import InMemoryRunner
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

USER = "person"
# How long one step may take: a model call and what the loop does around it.
STEP_SECONDS = 600.0


@dataclass(frozen=True)
class OutsideTool:
    """A tool the driver runs: what the model is told about it, nothing more."""

    name: str
    description: str
    parameters: dict[str, Any]


@dataclass(frozen=True)
class Call:
    """The agent called a tool and waits for its result."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Said:
    """The agent's reply to the person: the turn is over."""

    text: str


Step = Union[Call, Said]


@dataclass
class Usage:
    """What the model calls since the last look sent and wrote, in tokens."""

    model_calls: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0

    def add(self, event: Event) -> None:
        usage = event.usage_metadata
        if usage is None or event.partial:
            return
        self.model_calls += 1
        self.prompt_tokens += usage.prompt_token_count or 0
        self.cached_tokens += usage.cached_content_token_count or 0
        self.completion_tokens += usage.candidates_token_count or 0


class ConversationError(RuntimeError):
    """The ADK run failed, or a step took longer than it may."""


class _Loop:
    """One event loop on one thread, started at its first use."""

    _lock = threading.Lock()
    _loop: Optional[asyncio.AbstractEventLoop] = None

    @classmethod
    def get(cls) -> asyncio.AbstractEventLoop:
        with cls._lock:
            if cls._loop is None:
                loop = asyncio.new_event_loop()
                threading.Thread(target=loop.run_forever, name="adk-conversations", daemon=True).start()
                cls._loop = loop
            return cls._loop


class _HandedOver(BaseTool):
    """The ADK side of an outside tool: its call goes to the driver, and waits."""

    # The agent's own tools carry the harness's plan field, as a product's function
    # tools do. The harness reads this where it keeps a plan; plain ADK never looks.
    takes_plan_field = True

    def __init__(self, tool: OutsideTool, hand_over: Callable[[Call], asyncio.Future[Any]]) -> None:
        super().__init__(name=tool.name, description=tool.description)
        self._parameters = tool.parameters
        self._hand_over = hand_over

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=json.loads(json.dumps(self._parameters)),
        )

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        call_id = tool_context.function_call_id or uuid.uuid4().hex
        return await self._hand_over(Call(id=call_id, name=self.name, arguments=dict(args)))


def _reply_text(event: Event) -> str:
    """The words of a model's reply that calls nothing, or ''."""
    if event.partial or event.content is None or event.content.role != "model":
        return ""
    if event.get_function_calls():
        return ""
    return "".join(part.text for part in event.content.parts or [] if part.text and not part.thought).strip()


def question_text(arguments: dict[str, Any]) -> str:
    """An ``ask_person`` call as the person reads it: the question, then its options."""
    lines = [str(arguments.get("question", "")).strip()]
    for option in arguments.get("options") or []:
        if not isinstance(option, dict):
            continue
        label = str(option.get("label", "")).strip()
        consequence = str(option.get("consequence", "")).strip()
        lines.append(f"- {label}: {consequence}" if consequence else f"- {label}")
    return "\n".join(line for line in lines if line)


@dataclass
class _Turn:
    """What a run has told the driver so far, and the calls still waiting."""

    steps: queue.Queue[Union[Step, BaseException]] = field(default_factory=queue.Queue)
    waiting: dict[str, asyncio.Future[Any]] = field(default_factory=dict)


class Conversation:
    """One conversation with the app ``build`` makes from the tools it is handed.

    ``build`` gets the outside tools as ADK tools and returns the ``App``: it is where the
    caller chooses the model, the instruction and what stands around the loop.
    ``opening`` is what was said before the first step, as ``("model" | "user", text)``.
    ``ask_tool`` names the tool the agent asks the person with, when the app has one.
    """

    def __init__(
        self,
        build: Callable[[list[BaseTool]], App],
        tools: Sequence[OutsideTool],
        opening: Sequence[tuple[str, str]] = (),
        ask_tool: Optional[str] = None,
        step_seconds: float = STEP_SECONDS,
    ) -> None:
        self._loop = _Loop.get()
        self._turn = _Turn()
        self._app = build([_HandedOver(tool, self._hand_over) for tool in tools])
        self._runner = InMemoryRunner(app=self._app)
        self._session_id = uuid.uuid4().hex
        self._opening = list(opening)
        self._ask_tool = ask_tool
        self._step_seconds = step_seconds
        self._asked: Optional[str] = None
        self._running: Optional[Future[None]] = None
        self._usage = Usage()
        self._started = False

    # --- the driver's side: blocking, on the driver's thread ---------------------------

    def say(self, text: str) -> Step:
        """The person's message, or their answer to the question the agent asked."""
        if self._running is not None and not self._running.done():
            raise ConversationError("The agent is still waiting for a tool's result.")
        if self._asked is not None:
            message = types.Content(
                role="user",
                parts=[
                    types.Part(
                        function_response=types.FunctionResponse(
                            id=self._asked, name=self._ask_tool, response={"answer": text, "option": None}
                        )
                    )
                ],
            )
            self._asked = None
        else:
            message = types.Content(role="user", parts=[types.Part(text=text)])
        self._turn = _Turn()
        self._running = asyncio.run_coroutine_threadsafe(self._run(message, self._turn), self._loop)
        return self._next()

    def answer(self, call_id: str, result: Any) -> Step:
        """A call's result, as the tool returned it."""
        self._loop.call_soon_threadsafe(self._resolve, self._turn, call_id, result)
        return self._next()

    def take_usage(self) -> Usage:
        """The model calls since the last time this was asked."""
        usage, self._usage = self._usage, Usage()
        return usage

    def close(self) -> None:
        """Ends a run that is still going, such as one whose call nobody will answer."""
        if self._running is not None and not self._running.done():
            self._running.cancel()

    def _next(self) -> Step:
        try:
            step = self._turn.steps.get(timeout=self._step_seconds)
        except queue.Empty:
            self.close()
            raise ConversationError(f"No step from the agent in {self._step_seconds:.0f} seconds.") from None
        if isinstance(step, BaseException):
            raise ConversationError(f"The run failed: {type(step).__name__}: {step}") from step
        return step

    # --- the loop's side ---------------------------------------------------------------

    def _hand_over(self, call: Call) -> asyncio.Future[Any]:
        turn = self._turn
        waiting: asyncio.Future[Any] = self._loop.create_future()
        turn.waiting[call.id] = waiting
        turn.steps.put(call)
        return waiting

    @staticmethod
    def _resolve(turn: _Turn, call_id: str, result: Any) -> None:
        waiting = turn.waiting.pop(call_id, None)
        if waiting is None:
            turn.steps.put(KeyError(f"No call {call_id!r} is waiting for a result."))
        elif not waiting.done():
            waiting.set_result(result)

    async def _start(self) -> None:
        session = await self._runner.session_service.create_session(
            app_name=self._app.name, user_id=USER, session_id=self._session_id
        )
        agent = self._app.root_agent.name
        for role, text in self._opening:
            await self._runner.session_service.append_event(
                session,
                Event(
                    author=agent if role == "model" else "user",
                    invocation_id="opening",
                    content=types.Content(role=role, parts=[types.Part(text=text)]),
                ),
            )
        self._started = True

    async def _run(self, message: types.Content, turn: _Turn) -> None:
        said = ""
        asked: Optional[types.FunctionCall] = None
        try:
            if not self._started:
                await self._start()
            async for event in self._runner.run_async(
                user_id=USER, session_id=self._session_id, new_message=message
            ):
                self._usage.add(event)
                if event.long_running_tool_ids:
                    for call in event.get_function_calls():
                        if call.id in event.long_running_tool_ids and call.name == self._ask_tool:
                            asked = call
                if asked is not None and any(r.id == asked.id for r in event.get_function_responses()):
                    asked = None  # refused at once (a question it must fix): the run went on
                said = _reply_text(event) or said
        except asyncio.CancelledError:
            raise
        except Exception as error:  # the driver raises it, on its own thread
            turn.steps.put(error)
            return
        finally:
            for waiting in turn.waiting.values():
                waiting.cancel()
        if asked is not None and asked.id:
            self._asked = asked.id
            turn.steps.put(Said(question_text(dict(asked.args or {}))))
        else:
            turn.steps.put(Said(said))
