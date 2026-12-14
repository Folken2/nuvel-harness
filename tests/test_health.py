"""The service's /health says whether the session database answers (harness/service.py)."""

import asyncio
import contextlib

from fastapi.testclient import TestClient
from google.adk.sessions import DatabaseSessionService

from harness import service


def _built(tmp_path) -> service.Service:
    stores = service.Stores(session_uri=None, connect_args=lambda uri: {})
    return service.create_service(service.ServiceOptions(agents_dir=str(tmp_path)), stores, tasks=lambda runs: None)


def test_only_the_harness_health_route_is_left(tmp_path):
    # ADK's app brings a /health that checks nothing, and the first route that matches wins.
    built = _built(tmp_path)
    routes = [route for route in built.app.router.routes if getattr(route, "path", None) == "/health"]
    assert [route.endpoint.__module__ for route in routes] == ["harness.service"]
    assert TestClient(built.app).get("/health").json() == {"status": "ok"}


def test_a_database_that_does_not_answer_is_a_503_that_says_only_that(tmp_path, monkeypatch):
    async def down(sessions):
        return False

    monkeypatch.setattr(service, "database_answers", down)
    response = TestClient(_built(tmp_path).app).get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "down", "database": "down"}


def test_a_database_that_answers_is_up(tmp_path):
    sessions = DatabaseSessionService(f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}")
    assert asyncio.run(service.database_answers(sessions)) is True


def test_a_database_that_cannot_be_opened_is_down_and_logged_by_kind_only(tmp_path, caplog):
    sessions = DatabaseSessionService(f"sqlite+aiosqlite:///{tmp_path / 'missing' / 'sessions.db'}")
    assert asyncio.run(service.database_answers(sessions)) is False
    assert "OperationalError" in caplog.text
    assert str(tmp_path) not in caplog.text


def test_a_database_that_never_answers_is_down_within_the_timeout(tmp_path, monkeypatch):
    monkeypatch.setattr(service, "HEALTH_TIMEOUT_SECONDS", 0.2)
    sessions = DatabaseSessionService(f"sqlite+aiosqlite:///{tmp_path / 'sessions.db'}")

    @contextlib.asynccontextmanager
    async def stalled():
        await asyncio.sleep(30)
        yield

    monkeypatch.setattr(type(sessions.db_engine), "connect", lambda self: stalled())

    async def timed() -> tuple[bool, float]:
        loop = asyncio.get_running_loop()
        started = loop.time()
        answered = await service.database_answers(sessions)
        return answered, loop.time() - started

    answered, seconds = asyncio.run(timed())
    assert answered is False
    assert seconds < 2
