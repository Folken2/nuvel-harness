"""An agent's HTTP service: ADK's API server with the harness's runs and erasure on it.

A product's start-up reads its settings and calls these, then adds what is its own
(its routes, its token gate). Nothing here reads a setting or names a product:

- ``create_service`` builds ADK's app over the stores it is told, adds the health check
  and the run routes (runs/routes.py), and returns the app with its run registry.
- ``add_erasure_routes`` adds the two routes that delete what the agent keeps for a
  conversation or a person (erasure.py).
- ``add_compact_route`` adds the route that summarises a conversation's older turns when
  the person asks (runs/compact_now.py).
- ``asyncpg_uri`` and ``session_db_kwargs`` say how the session database is reached.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Optional
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from google.adk.apps.app import EventsCompactionConfig
from google.adk.artifacts import BaseArtifactService
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.cli.service_registry import get_service_registry
from google.adk.sessions import BaseSessionService, DatabaseSessionService, InMemorySessionService
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from .erasure import AgentDataEraser
from .ledger.context import StartReader
from .runs.compact_now import CompactOutcome, as_answer, compact_now
from .runs.quiet_watch import watching_quiet_runs
from .runs.registry import RunActive, RunRegistry
from .runs.routes import BASE as RUNS_BASE
from .runs.routes import add_run_routes
from .runs.tasks import TaskBoard
from .traces.options import TraceOptions
from .traces.sql_store import SqlTraceStore
from .traces.store import TraceStore
from .traces.tracing import Tracing, current_tracing, use_tracing

logger = logging.getLogger(__name__)

# A health check answers within this, so a stalled database reads as down, not as a
# check that never returns (a platform's own probe gives up sooner or later).
HEALTH_TIMEOUT_SECONDS = 3.0

__all__ = ["Service", "ServiceOptions", "Stores", "add_compact_route", "add_erasure_routes", "asyncpg_uri", "create_service", "session_db_kwargs"]


def asyncpg_uri(uri: str) -> str:
    """postgres(ql):// -> postgresql+asyncpg://, dropping libpq-only params."""
    parts = urlsplit(uri)
    scheme = "postgresql+asyncpg"
    query = [(k, v) for k, v in parse_qsl(parts.query) if k not in ("sslmode",)]
    return urlunsplit((scheme, parts.netloc, parts.path, urlencode(query), ""))


def is_local_db(uri: str) -> bool:
    parts = urlsplit(uri)
    socket_host = dict(parse_qsl(parts.query)).get("host", "")
    return parts.hostname in (None, "", "localhost", "127.0.0.1") or socket_host.startswith("/")


def session_db_kwargs(
    uri: str, connect_args: dict[str, Any], max_connections: Optional[int] = None
) -> dict[str, Any]:
    """SQLAlchemy engine options for the session database.

    pool_pre_ping checks a pooled connection before reusing it and
    pool_recycle replaces it after 5 minutes, so a connection dropped by a
    database restart or proxy timeout doesn't fail the user's next turn.
    ``connect_args`` are the service's own, its time limits among them; a database
    that isn't on this machine is reached over TLS.

    ``max_connections`` caps what one engine opens: that many stay pooled and none
    open beyond them, so a full pool waits for a connection (SQLAlchemy's
    ``pool_timeout``) instead of growing. None keeps SQLAlchemy's default of 5 plus
    10 overflow. Every engine the harness builds over the session database gets it,
    so their sum is a known share of the database's own connection limit.
    """
    kwargs: dict[str, Any] = {"pool_pre_ping": True, "pool_recycle": 300}
    if max_connections is not None:
        if max_connections < 1:
            raise ValueError(f"max_connections must be at least 1, got {max_connections}")
        kwargs["pool_size"] = max_connections
        kwargs["max_overflow"] = 0
    connect_args = dict(connect_args)
    if not is_local_db(uri):
        connect_args["ssl"] = "require"
    if connect_args:
        kwargs["connect_args"] = connect_args
    return kwargs


@dataclass(frozen=True)
class Stores:
    """Where the service keeps sessions and files.

    ``session_uri`` None means sessions in memory: nothing survives a restart, so nothing
    can be resumed. Whether that is allowed is the product's rule, checked before this.
    """

    session_uri: Optional[str]
    # The session engine's connect_args for a URI: the service's time limits.
    connect_args: Callable[[str], dict[str, Any]]
    artifact_uri: Optional[str] = None
    # Per engine: ADK's sessions, the resume reader and the eraser each open up to this
    # many, and the traces one more. None: SQLAlchemy's default pool (see session_db_kwargs).
    max_connections: Optional[int] = None

    def db_kwargs(self) -> dict[str, Any]:
        assert self.session_uri is not None
        return session_db_kwargs(
            self.session_uri, self.connect_args(self.session_uri), self.max_connections
        )

    def run_sessions(self) -> BaseSessionService:
        """The store a resume reads: the same database ADK was given."""
        if not self.session_uri:
            return InMemorySessionService()
        return DatabaseSessionService(asyncpg_uri(self.session_uri), **self.db_kwargs())

    def traces(self) -> Optional[TraceStore]:
        """Their place in the session database, over one connection: they are written one
        at a time. None with sessions in memory."""
        if not self.session_uri:
            return None
        kwargs = session_db_kwargs(self.session_uri, self.connect_args(self.session_uri), 1)
        return SqlTraceStore(create_async_engine(asyncpg_uri(self.session_uri), **kwargs))

    def eraser(self, files_to_clear: FilesToClear) -> AgentDataEraser:
        """Reaches the same stores ADK was given. Connects on first use."""
        engine: AsyncEngine | None = (
            create_async_engine(asyncpg_uri(self.session_uri), **self.db_kwargs())
            if self.session_uri
            else None
        )
        files = (
            get_service_registry().create_artifact_service(self.artifact_uri)
            if self.artifact_uri
            else None
        )
        return AgentDataEraser(engine, files_to_clear(files))


# Which of the artifact stores an erasure clears: a product leaves out one that isn't
# the agent's to clear.
FilesToClear = Callable[[Optional[BaseArtifactService]], Optional[BaseArtifactService]]


@dataclass(frozen=True)
class ServiceOptions:
    """What ADK's app is built with, besides the stores."""

    agents_dir: str
    reload_agents: bool = False
    extra_plugins: Sequence[str] = ()
    max_llm_calls: Optional[int] = None
    # Runs beside the service for as long as it does.
    lifespan: Optional[Callable[..., Any]] = None
    # The tools that only read: after a restart the model is asked to call one again,
    # where any other interrupted call is answered as unknown (runs/resume.py).
    safe_to_repeat: Collection[str] = ()
    # The runs people started that may be live at once; past it a new run is refused
    # with 503 "busy" (runs/registry.py). None: no cap.
    max_live_runs: Optional[int] = None
    # A run that has produced nothing for this many seconds is named in the log, once
    # (runs/quiet_watch.py): longer than the longest tool, or every slow step is named.
    # None: nothing is said.
    quiet_run_seconds: Optional[float] = None
    # What each run did, step by step (traces/). None: not kept.
    traces: Optional[TraceOptions] = TraceOptions()


@dataclass(frozen=True)
class Service:
    app: FastAPI
    # Runs that outlive the connection that started them. One registry, so one instance
    # of the service per deployment: see runs/registry.py.
    runs: RunRegistry
    # None when the options say so.
    tracing: Optional[Tracing] = None
    # The store the run routes read: ADK's own sessions, over a pool of its own.
    sessions: Optional[BaseSessionService] = None


_TRACE_PLUGIN = "harness.plugins.traces.TracePlugin"

Lifespan = Callable[..., Any]


def _beside(
    tracing: Optional[Tracing],
    lifespan: Optional[Lifespan],
    runs: RunRegistry,
    quiet_run_seconds: Optional[float],
) -> Optional[Lifespan]:
    """The product's lifespan, with traces written and quiet runs watched while it runs."""
    if tracing is None and quiet_run_seconds is None:
        return lifespan

    @contextlib.asynccontextmanager
    async def together(app: FastAPI) -> AsyncIterator[None]:
        async with contextlib.AsyncExitStack() as stack:
            if tracing is not None:
                await stack.enter_async_context(tracing.running())
            if quiet_run_seconds is not None:
                await stack.enter_async_context(watching_quiet_runs(runs, quiet_run_seconds))
            if lifespan is not None:
                await stack.enter_async_context(lifespan(app))
            yield

    return together


def create_service(
    options: ServiceOptions,
    stores: Stores,
    *,
    tasks: Callable[[RunRegistry], Optional[TaskBoard]],
) -> Service:
    """ADK's API server over ``stores``, with the health check and the run routes.

    Sessions in a database make every completed event durable, which is what lets an
    interrupted run resume.
    """
    tracing = Tracing(options.traces, options.traces.store or stores.traces()) if options.traces else None
    use_tracing(tracing)
    runs = RunRegistry(max_live_runs=options.max_live_runs)
    common: dict[str, Any] = dict(
        agents_dir=options.agents_dir,
        web=False,
        a2a=False,
        host="",
        url_prefix=None,
        reload_agents=options.reload_agents,
        extra_plugins=[*options.extra_plugins, *([_TRACE_PLUGIN] if tracing else [])],
        max_llm_calls=options.max_llm_calls,
        artifact_service_uri=stores.artifact_uri,
        lifespan=_beside(tracing, options.lifespan, runs, options.quiet_run_seconds),
    )
    if stores.session_uri:
        app = get_fast_api_app(
            session_service_uri=asyncpg_uri(stores.session_uri),
            session_db_kwargs=stores.db_kwargs(),
            **common,
        )
    else:
        app = get_fast_api_app(session_service_uri=None, use_local_storage=False, **common)

    if tracing is not None:
        # ADK has made the process's tracer provider by now.
        tracing.attach()

    # The resume reader's store: the health check pings its engine, so it opens no pool
    # of its own.
    run_sessions = stores.run_sessions()

    # ADK's app has a /health of its own that checks nothing, and the first route that
    # matches wins, so without this the one below is never reached.
    app.router.routes[:] = [
        route for route in app.router.routes if getattr(route, "path", None) != "/health"
    ]

    @app.get("/health")
    async def health():  # no return type: FastAPI would make it a response model
        # Ok only while the session database answers: without it no run can start or be
        # saved. The reason goes to the log, never to the caller.
        if not await database_answers(run_sessions):
            return JSONResponse({"status": "down", "database": "down"}, status_code=503)
        return {"status": "ok"}

    add_run_routes(app, runs, run_sessions, tasks(runs), options.safe_to_repeat)
    return Service(app, runs, tracing, run_sessions)


async def database_answers(sessions: BaseSessionService) -> bool:
    """Whether the session database answers ``select 1`` within the health timeout.
    Sessions in memory have no database, so they always answer."""
    if not isinstance(sessions, DatabaseSessionService):
        return True
    try:
        async with asyncio.timeout(HEALTH_TIMEOUT_SECONDS):
            async with sessions.db_engine.connect() as connection:
                await connection.execute(text("select 1"))
    except Exception as error:  # noqa: BLE001: any failure means down
        logger.warning("health: the session database didn't answer (%s)", type(error).__name__)
        return False
    return True


# (app name, user id, session id, or None for all of the person's) -> drops what it holds.
Forget = Callable[[str, str, Optional[str]], None]


def add_erasure_routes(
    app: FastAPI, runs: RunRegistry, eraser: AgentDataEraser, forget: Sequence[Forget] = ()
) -> None:
    """Deleting a conversation or a person: their runs stop, then what is kept goes.

    ``forget`` is for what a product's own pieces hold in this process's memory, such as
    ``TableToolset.forget``. Each is called once the runs have stopped, before the stores."""

    @app.delete("/erasure/apps/{app_name}/users/{user_id}/sessions/{session_id}")
    async def erase_conversation(app_name: str, user_id: str, session_id: str):
        runs.stop_all_of(app_name, user_id, session_id)
        for drop in forget:
            drop(app_name, user_id, session_id)
        erased = await eraser.erase_conversation(app_name, user_id, session_id)
        if (tracing := current_tracing()) is not None:
            await tracing.erase(app_name, user_id, session_id)
        return erased.as_dict()

    @app.delete("/erasure/apps/{app_name}/users/{user_id}")
    async def erase_user(app_name: str, user_id: str):
        runs.stop_all_of(app_name, user_id)
        for drop in forget:
            drop(app_name, user_id, None)
        erased = await eraser.erase_user(app_name, user_id)
        if (tracing := current_tracing()) is not None:
            await tracing.erase(app_name, user_id)
        return erased.as_dict()


def add_compact_route(
    service: Service, config: EventsCompactionConfig, read_start: Optional[StartReader] = None
) -> None:
    """``POST /runs/.../compact``: the session up to its last reply becomes a summary now.

    ``config`` is what ``events_compaction`` gave the app. The body is ``{"state": {...}}``,
    the state a turn would start with; ``read_start`` reads whose ledger entry the summary's
    call goes under from it, as ``LedgerPlugin`` does for a run."""
    sessions = service.sessions
    if sessions is None:
        raise ValueError("the service has no session store")

    @service.app.post(f"{RUNS_BASE}/compact")
    async def compact(app_name: str, user_id: str, session_id: str, request: Request) -> JSONResponse:
        try:
            state = (await request.json())["state"]
        except (ValueError, KeyError, TypeError):
            state = None
        if not isinstance(state, dict):
            return JSONResponse({"error": "invalid_body"}, status_code=400)
        start = read_start(state) if read_start else None
        try:
            result = await compact_now(service.runs, sessions, (app_name, user_id, session_id), config, start)
        except RunActive:
            return JSONResponse({"error": "run_active"}, status_code=409)
        status = 502 if result.outcome is CompactOutcome.FAILED else 200
        return JSONResponse(as_answer(result), status_code=status)
