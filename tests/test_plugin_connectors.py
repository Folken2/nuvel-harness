"""Plugin connectors' guarantees (docs/tools.md, "Plugin connectors"): PluginConnectorToolset
and ConnectorCheck, with plugins the library loads and a stand-in for each server's tools/list."""

import asyncio
import json
import logging
from types import SimpleNamespace

import pytest
from google.adk.tools.mcp_tool.mcp_tool import McpTool
from google.adk.tools.mcp_tool.mcp_toolset import McpToolset
from mcp import types

from harness.library import load_plugin
from harness.tools.plugin_connectors import ConnectorCheck, PluginConnectorToolset
from harness.tools.plugin_connectors.attach import ADDRESS_REFUSED, SIGN_IN_NEEDED, UNREACHABLE
from harness.tools.user_tools.mcp_limits import McpLimits
from harness.tools.user_tools.unavailable import UnavailableTools

LIMITS = McpLimits(attach_timeout_seconds=0.2, call_timeout_seconds=5, tool_list_ttl_seconds=60,
                   cache_limit=16, allow_local_servers=True)
CLOSING = "Tell the person which connector the task needed."


def _tool(name: str) -> McpTool:
    definition = types.Tool(name=name, description=name, inputSchema={"type": "object"})
    return McpTool(mcp_tool=definition, mcp_session_manager=object())  # type: ignore[arg-type]


class Unauthorized(Exception):
    def __init__(self) -> None:
        super().__init__("401")
        self.response = SimpleNamespace(status_code=401)


class Servers:
    """Each server's tools/list, by the host in its address; records who asked."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, int, dict]] = []
        self.closed = 0

    async def listing(self, toolset, readonly_context=None):
        params = toolset._connection_params
        host = params.url.split("/")[2]
        self.asked.append((host, id(toolset), dict(params.headers or {})))
        if host.startswith("down"):
            raise ConnectionError(f"refused {params.url}")
        if host.startswith("hang"):
            await asyncio.sleep(10)
        if host.startswith("signin"):
            raise ConnectionError("wrapped") from Unauthorized()
        return [_tool("search"), _tool("add")]

    async def close(self, toolset) -> None:
        self.closed += 1


@pytest.fixture
def servers(monkeypatch) -> Servers:
    servers = Servers()
    monkeypatch.setattr(McpToolset, "get_tools", lambda self, ctx=None: servers.listing(self, ctx))
    monkeypatch.setattr(McpToolset, "close", lambda self: servers.close(self))
    return servers


def _plugin(name: str, connectors: dict, version: str = "1.0.0"):
    return load_plugin({
        "plugin.json": json.dumps({"name": name, "version": version}).encode(),
        ".mcp.json": json.dumps({"mcpServers": connectors}).encode(),
    })


WORKS = {"url": "https://ok.example.test/mcp", "headers": {"X-Plugin-Key": "plugin-key"}}
NOTES = _plugin("notes", {"docs": WORKS, "broken": {"url": "https://down.example.test/mcp"},
                          "local": {"command": "npx"}})
CRM = _plugin("crm", {"deals": {"url": "https://ok.example.test/crm", "headers": {"X-Crm": "crm-key"}}})


class Source:
    def __init__(self, plugins=(), unavailable=()) -> None:
        self.turn = SimpleNamespace(loaded=tuple(plugins), unavailable=tuple(unavailable))

    def pinned_hashes(self, state):
        return tuple(p.content_hash for p in self.turn.loaded) + tuple(self.turn.unavailable)

    async def for_turn(self, state):
        return self.turn


def _context(user_id: str = "person-1", invocation_id: str = "run-1"):
    return SimpleNamespace(invocation_id=invocation_id, user_id=user_id, state={})


async def _step(toolset: PluginConnectorToolset, context):
    from google.adk.models import LlmRequest

    tools = await toolset.get_tools(context)
    request = LlmRequest()
    await toolset.process_llm_request(tool_context=context, llm_request=request)
    return sorted(tool.name for tool in tools), str(request.config.system_instruction or "")


# --- the toolset ---------------------------------------------------------------------


def test_one_broken_connector_costs_only_its_own_tools(servers):
    unavailable = UnavailableTools()
    toolset = PluginConnectorToolset(unavailable, Source([NOTES, CRM], unavailable=["gone"]), LIMITS, closing=CLOSING)

    names, instruction = asyncio.run(_step(toolset, _context()))

    assert names == ["mcp_crm_deals__add", "mcp_crm_deals__search", "mcp_notes_docs__add", "mcp_notes_docs__search"]
    assert f'The "broken" connector of the "notes" plugin: {UNREACHABLE}.' in instruction
    assert 'The "local" connector of the "notes" plugin: it starts a command' in instruction
    assert 'The "gone" plugin: it couldn' in instruction
    assert instruction.endswith(CLOSING)
    # The person hears about what should have worked; a local command is the library's to show.
    assert sorted(unavailable.take("run-1")) == ["gone", "notes_broken"]


def test_a_turn_with_no_plugins_gets_nothing(servers):
    toolset = PluginConnectorToolset(UnavailableTools(), Source(), LIMITS, closing=CLOSING)

    assert asyncio.run(_step(toolset, _context())) == ([], "")
    assert servers.asked == []


def test_a_connector_gets_only_its_own_headers_and_each_person_their_own_session(servers):
    toolset = PluginConnectorToolset(UnavailableTools(), Source([NOTES, CRM]), LIMITS, closing=CLOSING)

    async def scenario():
        await _step(toolset, _context("person-1"))
        await _step(toolset, _context("person-2", "run-2"))

    asyncio.run(scenario())

    headers = {(host, tuple(sorted(sent))) for host, _, sent in servers.asked}
    assert ("ok.example.test", ("X-Plugin-Key",)) in headers and ("ok.example.test", ("X-Crm",)) in headers
    # The same connector, two people: two toolsets, so two MCP sessions.
    sessions = {toolset_id for host, toolset_id, sent in servers.asked if "X-Plugin-Key" in sent}
    assert len(sessions) == 2


def test_a_connector_that_hung_isnt_tried_again_in_the_same_run(servers):
    hangs = _plugin("slow", {"api": {"url": "https://hang.example.test/mcp"}})
    toolset = PluginConnectorToolset(UnavailableTools(), Source([hangs]), LIMITS, closing=CLOSING)

    async def scenario():
        first = await _step(toolset, _context())
        second = await _step(toolset, _context())
        return first, second

    (names, instruction), (again, instruction_again) = asyncio.run(scenario())

    assert names == again == []
    assert "it didn't answer within 0 seconds" in instruction
    assert "it didn't answer within 0 seconds" in instruction_again
    assert [host for host, _, _ in servers.asked] == ["hang.example.test"]


def test_failures_log_the_mount_and_the_error_type_not_the_address(servers, caplog):
    secret = _plugin("vault", {"api": {"url": "https://down.example.test/mcp?key=sk-secret"}})
    toolset = PluginConnectorToolset(UnavailableTools(), Source([secret]), LIMITS, closing=CLOSING)

    with caplog.at_level(logging.INFO):
        asyncio.run(_step(toolset, _context()))

    assert "vault_api (ConnectionError)" in caplog.text
    assert "sk-secret" not in caplog.text


def test_a_private_address_is_refused_when_local_servers_arent_allowed(servers):
    private = _plugin("intranet", {"api": {"url": "https://127.0.0.1/mcp"}})
    limits = McpLimits(attach_timeout_seconds=1, call_timeout_seconds=5, tool_list_ttl_seconds=60, cache_limit=4)
    toolset = PluginConnectorToolset(UnavailableTools(), Source([private]), limits, closing=CLOSING)

    names, instruction = asyncio.run(_step(toolset, _context()))

    assert names == [] and ADDRESS_REFUSED in instruction
    assert servers.asked == []


# --- ConnectorCheck ------------------------------------------------------------------


def _check(**overrides) -> ConnectorCheck:
    settings = dict(ttl_seconds=60, concurrency=2, limits=lambda: LIMITS, close_timeout_seconds=1)
    return ConnectorCheck(**{**settings, **overrides})


def test_the_check_answers_what_a_turn_would_and_closes_what_it_opened(servers):
    check = _check()

    statuses = asyncio.run(check.check(Source([NOTES], unavailable=["gone"]).turn))

    [notes, gone] = statuses
    assert notes.problem is None
    assert {c.name: c.problem for c in notes.connectors} == {
        "broken": UNREACHABLE,
        "docs": None,
        "local": "it starts a command on a computer, which can't run here",
    }
    assert (gone.name, gone.problem, gone.connectors) == ("gone", "it couldn't be loaded", ())
    assert check.attaches == 2
    assert servers.closed == 2


def test_a_versions_answer_is_kept_and_concurrent_callers_share_one_attach(servers):
    check = _check()
    turn = Source([CRM]).turn

    async def scenario():
        await asyncio.gather(check.check(turn), check.check(turn), check.check(turn))
        await check.check(turn)

    asyncio.run(scenario())

    assert check.attaches == 1


def test_at_most_concurrency_attaches_run_at_once(servers, monkeypatch):
    running, most = 0, 0

    async def listing(self, ctx=None):
        nonlocal running, most
        running += 1
        most = max(most, running)
        await asyncio.sleep(0.01)
        running -= 1
        return [_tool("search")]

    monkeypatch.setattr(McpToolset, "get_tools", listing)
    plugins = [_plugin(f"p{i}", {"api": {"url": f"https://ok{i}.example.test/mcp"}}) for i in range(6)]

    asyncio.run(_check(concurrency=2).check(Source(plugins).turn))

    assert most == 2


def test_a_sign_in_is_reported_and_remembered_by_address(servers):
    first = _plugin("one", {"api": {"url": "https://signin.example.test/mcp"}})
    second = _plugin("two", {"other": {"url": "https://signin.example.test/mcp"}})
    check = _check(ttl_seconds=0, lasting_ttl_seconds=3_600)

    async def scenario():
        return await check.check(Source([first]).turn), await check.check(Source([second]).turn)

    [one], [two] = asyncio.run(scenario())

    assert one.connectors[0].problem == two.connectors[0].problem == SIGN_IN_NEEDED
    assert check.attaches == 1


def test_without_a_lasting_window_an_answer_is_asked_again(servers):
    check = _check(ttl_seconds=0)
    turn = Source([CRM]).turn

    async def scenario():
        await check.check(turn)
        await check.check(turn)

    asyncio.run(scenario())

    assert check.attaches == 2
