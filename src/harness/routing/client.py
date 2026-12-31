"""The LiteLLM client: adds the turn's key, retries, and falls back to a router.

A maker's API refuses a call when its key was revoked or it doesn't know the id
``routing/direct.py`` guessed. Either way the same request goes to the fallback router,
so a stored key can only add a route, never break a turn. A rate limit or an
overloaded server is waited out and sent again, then falls back the same way; a
request too long for the model is sent once more with older tool results masked.
``routing/retry_policy.py`` decides each step.

A request that ends in messages after its last tool result (a file or a picture
attached for one step, a note) has its moving cache point put on that tool result, and a point marks where the step
before ended, so a wide step still reads the previous write back (``context/cache_points.py``), so the next
request reads the cached prefix back.

Where a product turns it on, each request's tool results go out leaned
(``context/lean_results.py``): the text a tool wrote, without the JSON around it that
only a program reads. Only the request changes, on every route alike.

What a request carries beyond that is handed in, since it is a router's or a product's
business, not this client's: transforms of a call's arguments, and preferences, which
are arguments the call goes without when an API doesn't take them. A product passes
both in when it builds the client.
"""

from __future__ import annotations

import asyncio
import logging
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import litellm

from ..context.cache_points import steady_cache_points, with_lookback_point
from ..context.lean_results import lean_tool_messages
from ..context.masking import mask_old_tool_results
from ..ledger import meter
from ..ledger.client import MeteredLiteLLMClient
from ..runs.model_streams import track
from . import retry_policy
from .said_in_time import heard, in_time
from ..runs.retry_window import current_window, wait_left
from .turn_route import current_route

logger = logging.getLogger(__name__)


# LiteLLM's own flag for "not a call for its MCP gateway". Without it, every call
# with tools imports the proxy's MCP client first, which needs mcp 2.x; this
# service is on mcp 1.x, which ADK's toolsets and our address guard are built on.
# Tools here are ADK's function declarations, never LiteLLM's MCP tools, and
# LiteLLM drops the flag before the request goes out.
_NOT_FOR_THE_MCP_GATEWAY = {"_skip_mcp_handler": True}

# The OpenAI SDK under LiteLLM's OpenAI-compatible calls retries a refused request
# twice by itself, so those requests would be no ledger attempt (seen with the scripted
# model: three requests for one call). Our loop does the retries; LiteLLM consumes the
# flag and sends nothing for it. LiteLLM has retries of its own as well, off unless
# something in the process sets ``litellm.num_retries``, as a library a product imports
# may: with it set, a failing request went out that many more times inside one attempt,
# each one a whole time limit for an API that stalls.
_NO_HIDDEN_RETRIES = {"max_retries": 0, "num_retries": 0}


@dataclass(frozen=True)
class ClientSettings:
    retry: retry_policy.Settings
    # The longest one call may spend waiting between its retries.
    retry_budget_seconds: float
    # A request too long for its model is sent again with the tool results of all but
    # this many latest steps masked.
    overflow_kept_steps: int
    # How long a request may go without a byte from the model's API, in seconds, before
    # it fails as timed out: before the answer starts, and between a stream's chunks, so
    # a stalled stream ends the call instead of holding the run. A long answer that keeps
    # streaming is never cut. 0: no limit of ours, LiteLLM's own default applies.
    request_timeout_seconds: float = 0
    # How long a streamed answer may go without saying anything, in seconds: the wait for
    # its first chunk, and between two. Bytes that are no part of the answer don't count,
    # so a router that keeps the connection warm while its provider is stuck ends here,
    # where the limit above never would (routing/said_in_time.py). Leave room for a model
    # that reasons before it answers. 0: no limit.
    quiet_stream_seconds: float = 0
    # The same for an answer that isn't streamed, which says everything at once: how long
    # the whole request may take. 0: no limit.
    whole_answer_seconds: float = 0
    # Models, by the start of their id ("provider/"), whose calls take neither of the two
    # limits above. For an adapter that hands over nothing while its model works, a tool
    # call it gives only once whole: a long one would be ended while it is being written.
    # Such a call keeps the limit on bytes, or its adapter's own.
    no_answer_limits_for: tuple[str, ...] = ()
    # Send each tool result as the text its tool wrote, without the JSON envelope around
    # it or a second copy of its data (context/lean_results.py). Off unless a product
    # turns it on: it changes what the model reads, though nothing of what a tool said.
    lean_tool_results: bool = False


# (model, the call's arguments) -> the arguments to send.
Transform = Callable[[str, dict[str, Any]], dict[str, Any]]
# model -> arguments to add when the API takes them, and to leave out when it doesn't.
Preference = Callable[[str], dict[str, Any]]


class KeyedLiteLLMClient(MeteredLiteLLMClient):
    """Each request it sends is one ledger attempt (``ledger/client.py``); a
    fallback to the router is the same call's next attempt.

    ``settings`` is asked at each call, so a setting read from the environment is the
    one in force then. ``call_transforms`` see the model the call asked for, once;
    ``request_transforms`` and ``preferences`` see the model each request goes to, which
    after a fallback is another API's.
    """

    def __init__(
        self,
        settings: Callable[[], ClientSettings],
        *,
        call_transforms: Sequence[Transform] = (),
        request_transforms: Sequence[Transform] = (),
        preferences: Sequence[Preference] = (),
        on_whole_answer: Callable[[Any], None] | None = None,
    ) -> None:
        super().__init__(on_whole_answer)
        self._settings = settings
        self._call_transforms = tuple(call_transforms)
        self._request_transforms = tuple(request_transforms)
        self._preferences = tuple(preferences)

    async def acompletion(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        kwargs = {**kwargs, **_NOT_FOR_THE_MCP_GATEWAY, **_NO_HIDDEN_RETRIES}
        for transform in self._call_transforms:
            kwargs = transform(str(model), kwargs)
        meter.new_call()
        try:
            response = await self._routed(model, messages, tools, **kwargs)
        except Exception as error:
            retry_policy.given_up(error)
            raise
        finally:
            meter.end_call()
        # A streamed answer goes in its run's scope, so a Stop can close it.
        return track(response)

    async def _routed(self, model: Any, messages: Any, tools: Any, **kwargs: Any) -> Any:
        """The call on its route, then on the fallback, each step from ``retry_policy``.

        Every request below is one ledger attempt (``MeteredLiteLLMClient``), so a
        retry or a fallback is the same call's next attempt.
        """
        settings = self._settings()
        if settings.lean_tool_results and isinstance(messages, list):
            messages = lean_tool_messages(messages)
        if "cache_control_injection_points" in kwargs and isinstance(messages, list):
            kwargs = {
                **kwargs,
                "cache_control_injection_points": with_lookback_point(
                    messages, steady_cache_points(messages, kwargs["cache_control_injection_points"])
                ),
            }
        if settings.request_timeout_seconds > 0 and "timeout" not in kwargs:
            kwargs = {**kwargs, "timeout": settings.request_timeout_seconds}
        route = current_route()
        targets = [(model, kwargs if route is None else {**kwargs, "api_key": route.api_key})]
        if route is not None and route.fallback_model is not None:
            fallback = {k: v for k, v in kwargs.items() if k != "api_key"}
            if route.fallback_key:
                fallback["api_key"] = route.fallback_key
            targets.append((route.fallback_model, fallback))
        call_wait_left = settings.retry_budget_seconds
        window = current_window()
        shrunk = False
        for position, (target, target_kwargs) in enumerate(targets):
            retries_done = 0
            while True:
                try:
                    return await self._requested(settings, target, messages, tools, **target_kwargs)
                except Exception as error:
                    kind = retry_policy.classify(error)
                    step = retry_policy.next_step(
                        kind,
                        retries_done=retries_done,
                        shrunk=shrunk,
                        has_fallback=position + 1 < len(targets),
                        delay=retry_policy.server_delay(error),
                        settings=settings.retry,
                        jitter=random.random(),
                        wait_left=wait_left(call_wait_left, window),
                    )
                    # Never the provider's text in the log: it can carry the URL or a key.
                    if isinstance(step, retry_policy.Retry):
                        logger.warning(
                            "%s: %s (%s); trying again in %.1fs",
                            target, kind.value, type(error).__name__, step.delay,
                        )
                        call_wait_left -= step.delay
                        if window is not None:
                            window.wait_left -= step.delay
                        await asyncio.sleep(step.delay)
                        retries_done += 1
                        continue
                    if isinstance(step, retry_policy.Shrink):
                        smaller = mask_old_tool_results(messages, settings.overflow_kept_steps)
                        shrunk = True
                        if smaller is not None:
                            logger.warning("%s: too long for its context; masking older tool results", target)
                            messages = smaller
                            continue
                    if isinstance(step, retry_policy.FallBack):
                        logger.warning(
                            "%s: %s (%s); using %s",
                            target, kind.value, type(error).__name__, targets[position + 1][0],
                        )
                        break
                    raise
        raise AssertionError("unreachable: the last route gives up rather than falling back")

    async def _requested(
        self, settings: ClientSettings, model: Any, messages: Any, tools: Any, **kwargs: Any
    ) -> Any:
        """One request, with what this model's API should carry.

        LiteLLM refuses an argument it knows a model lacks (a reasoning effort of
        ``minimal`` on a model with no such effort, say) before anything is sent. The
        request then goes without the preferences, at the model's own defaults: a
        preference is never a reason to fail a turn.
        """
        for transform in self._request_transforms:
            kwargs = transform(str(model), kwargs)
        preferred: dict[str, Any] = {}
        for preference in self._preferences:
            preferred.update(preference(str(model)))
        if not preferred:
            return await self._said_in_time(settings, model, messages, tools, **kwargs)
        try:
            return await self._said_in_time(settings, model, messages, tools, **{**kwargs, **preferred})
        except litellm.UnsupportedParamsError:
            logger.warning("%s doesn't take %s; using its default", model, preferred)
        return await self._said_in_time(settings, model, messages, tools, **kwargs)

    async def _said_in_time(
        self, settings: ClientSettings, model: Any, messages: Any, tools: Any, **kwargs: Any
    ) -> Any:
        """The request, given up when its answer doesn't come (``routing/said_in_time.py``).

        The metered client reads a stream's first chunk before it returns, so the wait
        for that chunk is inside this one, and still the same ledger attempt.
        """
        if str(model).startswith(settings.no_answer_limits_for or ("\0",)):
            return await super().acompletion(model, messages, tools, **kwargs)
        if kwargs.get("stream"):
            limit, waited_for = settings.quiet_stream_seconds, "the model's stream said nothing"
        else:
            limit, waited_for = settings.whole_answer_seconds, "the model gave no answer"
        response = await in_time(
            super().acompletion(model, messages, tools, **kwargs), limit, str(model), waited_for
        )
        return heard(response, settings.quiet_stream_seconds, str(model))
