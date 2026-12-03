"""Whether a provider refused a request because it is too long for the model's context.

LiteLLM raises ``ContextWindowExceededError`` for some makers' wording only. Behind a
router the same refusal often arrives as a plain bad request, so the error's text is what
decides here: it is matched against the phrases model APIs and the routers in front of
them use for this refusal.

Written from scratch on an idea from two open-source agent harnesses that keep such lists,
pi (``packages/ai/src/utils/overflow.ts``) and opencode
(``packages/ai/src/provider-error.ts``): they showed which APIs word it how. The
expressions are this module's own; the phrases are the APIs'.

A throttling message can also talk about tokens ("too many tokens, please wait"). A text
that reads as throttling is never overflow, whatever else it says: a rate limit is waited
out and retried, a too-long request is shrunk (``routing/retry_policy.py``).
"""

from __future__ import annotations

import re

# What a too-long refusal says, one entry per way of saying it. Each is searched for
# anywhere in the text, case ignored.
_TOO_LONG = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Error codes and type names carried in a JSON body or an exception's name.
        r"context_length_exceeded",
        r"request_too_large",
        r"context ?window ?exceeded",
        # "... maximum context length is 128000 tokens", "... with 32768 maximum context
        # length", "exceeds the maximum context length".
        r"maximum (?:context|prompt) length",
        r"max(?:imum)? context length exceeded",
        # "... exceeds the context window", "exceeds the available context size".
        r"exceeds? (?:the )?(?:\w+ )?context (?:window|size|length)",
        # "Input exceeds the maximum allowed input length of 32,000 tokens".
        r"exceeds? (?:the )?maximum (?:allowed )?(?:input|prompt) length",
        # "The input token count (n) exceeds the maximum number of tokens allowed (m)".
        r"token count \(?\d*\)? exceeds the maximum",
        # "prompt is too long: 210000 tokens > 200000", "Input is too long for the model".
        r"\b(?:prompt|input|request) (?:is )?too long\b",
        # "The input (5000 tokens) is longer than the model's context length (4096 tokens)."
        r"longer than .{0,20}context length",
        # "exceeded model token limit: 262144".
        r"exceeded (?:the )?model(?:'s)? token limit",
        # "Please reduce the length of the messages or completion."
        r"reduce the length of the (?:messages|prompt|input)",
    )
)

# Throttling, in the words APIs use for it: never overflow.
_THROTTLED = re.compile(
    r"\brate.?limit|too many (?:tokens|requests)|throttl|please (?:wait|slow down)|per (?:second|minute|hour|day)\b",
    re.IGNORECASE,
)


def is_context_overflow(message: str) -> bool:
    """Whether an error's text says the request didn't fit the model's context."""
    if not message or _THROTTLED.search(message):
        return False
    return any(pattern.search(message) for pattern in _TOO_LONG)
