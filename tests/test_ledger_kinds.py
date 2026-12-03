"""A kind nobody registered: found at start-up, and never fails the call it meters."""

import asyncio
import logging
from types import SimpleNamespace
from collections.abc import Iterator
from typing import Any

import pytest

from harness import ledger
from harness.ledger import MODEL, TOOL, Kind, LedgerRegistry, REGISTRY, UnregisteredKind, meter, tool_meter
from harness.ledger.context import LedgerContext, RunLedger, set_run_ledger
from harness.ledger.writer import LedgerWriter, install

KIND = Kind("agent.model_call", "model", "chat", "assistant_response")


class _Store:
    def __init__(self) -> None:
        self.started: list[dict[str, Any]] = []

    async def start(self, values: dict[str, Any]) -> None:
        self.started.append(values)

    async def settle(self, key: str, values: dict[str, Any]) -> None:
        return None


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch) -> Iterator[LedgerRegistry]:
    """The shared registry, emptied of kinds for this test only."""
    monkeypatch.setattr(REGISTRY, "_kinds", {})
    yield REGISTRY
    install(None)
    set_run_ledger(None)


def test_require_names_every_kind_that_is_missing(registry: LedgerRegistry) -> None:
    registry.add_kind(MODEL, KIND)
    registry.require([MODEL])
    with pytest.raises(UnregisteredKind) as raised:
        registry.require([MODEL, "advisor", TOOL])
    assert "advisor" in str(raised.value) and TOOL in str(raised.value)
    assert isinstance(raised.value, LookupError)


def test_connecting_a_store_with_an_unregistered_kind_fails_at_start_up(registry: LedgerRegistry) -> None:
    with pytest.raises(UnregisteredKind, match=MODEL):
        ledger.connect(_Store())
    registry.add_kind(MODEL, KIND)
    with pytest.raises(UnregisteredKind, match="advisor"):
        ledger.connect(_Store(), kinds=["advisor"])
    registry.add_kind("advisor", KIND)
    ledger.connect(_Store(), kinds=["advisor"])


def test_connecting_nothing_checks_nothing(registry: LedgerRegistry) -> None:
    ledger.connect(None, kinds=["never-registered"])


def _running(store: _Store) -> RunLedger:
    install(LedgerWriter(store))
    run = RunLedger(context=LedgerContext(interaction_id="i1", run_id="r1"), rates=None, requested_model=None)
    set_run_ledger(run)
    return run


def test_an_unregistered_kind_at_call_time_leaves_the_call_alone_and_writes_no_row(
    registry: LedgerRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    async def go() -> None:
        store = _Store()
        run = _running(store)
        with caplog.at_level(logging.ERROR, logger="harness.ledger"):
            with meter.metering_as("never-registered", call_id="c1"):
                meter.new_call()
                assert meter.begin_attempt("some/model") is None
                meter.begin_attempt("some/model")
                meter.attempt_failed(RuntimeError("refused"))
                meter.end_call()
        await LedgerWriter(store).drain(run)
        assert store.started == []
        assert run.open_operation is None
        logged = [r for r in caplog.records if "never-registered" in r.getMessage()]
        assert len(logged) == 1

    asyncio.run(go())


def test_an_unregistered_tool_kind_leaves_the_tool_call_alone_and_writes_no_row(registry: LedgerRegistry) -> None:
    async def go() -> None:
        store = _Store()
        run = _running(store)
        tool = SimpleNamespace(name="lookup")
        tool_meter.begin(tool, "call-1")
        tool_meter.finish("call-1", {"ok": True})
        await LedgerWriter(store).drain(run)
        assert store.started == []
        assert run.open_tools == {}

    asyncio.run(go())


def test_a_registered_kind_still_writes_its_row(registry: LedgerRegistry) -> None:
    async def go() -> None:
        registry.add_kind(MODEL, KIND)
        store = _Store()
        run = _running(store)
        assert meter.begin_attempt("some/model") is not None
        await LedgerWriter(store).drain(run)
        assert [row["event_type"] for row in store.started] == ["agent.model_call"]

    asyncio.run(go())
