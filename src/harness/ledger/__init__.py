"""The usage ledger, from the agent's side: every model and compaction call it makes.

``connect`` gives it somewhere to write and somewhere to price from (``stores.py``);
with nothing connected, nothing is recorded and runs go on as before. ``sweeping``
runs the stale-work sweep beside a service, closing work left open
(``stale.py``). Which database, and how long a run may take, are the product's settings,
passed to ``connect`` and the sweep at its start-up.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterable
from typing import AsyncIterator, Optional

from .client import MeteredLiteLLMClient
from .context import LedgerContext, RunStart, context_from_state, current_run_ledger
from .direct_call import one_call_at_a_time
from .entries import RequestedModel, settled_entry
from .registry import COMPACTION, IMAGE, Kind, LedgerRegistry, MODEL, ModelIds, REGISTRY, TOOL, UnregisteredKind
from .stale import sweep_forever
from .stores import INVOCATION_KINDS, Prices, Store
from .task_entry import open_task_state
from .writer import LedgerWriter, current_writer, install


def connect(store: Optional[Store], catalogue: Optional[Prices] = None, *, kinds: Iterable[str] = ()) -> None:
    """Where the ledger's rows go and where prices come from. None: nothing is recorded.

    With a store, every kind the product will write must be registered by now:
    ``MODEL`` always, and each of ``kinds`` (``COMPACTION``, ``TOOL``, ``IMAGE``, the
    product's own). A missing one raises ``UnregisteredKind`` here, at start-up, rather
    than in the middle of a run."""
    if store is not None:
        REGISTRY.require([MODEL, *kinds])
    install(LedgerWriter(store, catalogue) if store is not None else None)


@contextlib.asynccontextmanager
async def sweeping(ceiling_seconds: float) -> AsyncIterator[None]:
    """The stale-work sweep while the block runs; nothing without a ledger.
    ``ceiling_seconds`` is the longest a run may take: work older than that is stale."""
    writer = current_writer()
    task = (
        asyncio.create_task(
            sweep_forever(writer.store, writer.catalogue, ceiling_seconds=ceiling_seconds)
        )
        if writer is not None
        else None
    )
    try:
        yield
    finally:
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


__all__ = [
    "COMPACTION",
    "connect",
    "context_from_state",
    "current_run_ledger",
    "direct_call",
    "IMAGE",
    "INVOCATION_KINDS",
    "Kind",
    "LedgerContext",
    "LedgerRegistry",
    "meter",
    "MeteredLiteLLMClient",
    "MODEL",
    "ModelIds",
    "one_call_at_a_time",
    "open_task_state",
    "overage",
    "Prices",
    "REGISTRY",
    "RequestedModel",
    "RunStart",
    "settled_entry",
    "Store",
    "sweeping",
    "TOOL",
    "UnregisteredKind",
]
