"""The auth package's guarantees (docs/auth.md): TokenCheck and TokenGate."""

import asyncio
import json
import logging
import time
from dataclasses import dataclass

import jwt
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from harness.auth import InvalidToken, Refused, TokenCheck, TokenGate
from harness.auth.middleware import internal_caller
from harness.auth.refusal_log import RefusalLog

SECRET = "test-secret-new-" + "n" * 32
OLD_SECRET = "test-secret-old-" + "o" * 32
ISSUER, AUDIENCE = "test-web", "test-agent"


@dataclass(frozen=True)
class Caller:
    user_id: str
    scope: str
    team: object


def _read_claims(user_id: str, scope: str, claims) -> Caller:
    return Caller(user_id, scope, claims.get("team"))


def _check(scopes: frozenset[str] = frozenset({"chat", "erase"})) -> TokenCheck:
    return TokenCheck(issuer=ISSUER, audience=AUDIENCE, scopes=scopes, read_claims=_read_claims)


def _token(secret: str = SECRET, algorithm: str = "HS256", drop: tuple[str, ...] = (), **claims) -> str:
    now = int(time.time())
    body = {"exp": now + 300, "iat": now, "sub": "person-1", "aud": AUDIENCE, "iss": ISSUER, "scope": "chat", **claims}
    for name in drop:
        body.pop(name)
    return jwt.encode(body, secret, algorithm=algorithm)


def _invalid(raw: str, secrets=(SECRET,), check: TokenCheck | None = None) -> str:
    with pytest.raises(InvalidToken) as raised:
        (check or _check()).verify(raw, list(secrets))
    return str(raised.value)


# --- TokenCheck ----------------------------------------------------------------------


def test_a_good_token_is_read_into_the_callers_own_shape():
    assert _check().verify(_token(team="blue"), [SECRET]) == Caller("person-1", "chat", "blue")


def test_each_secret_is_tried_newest_first():
    assert _check().verify(_token(secret=OLD_SECRET), [SECRET, OLD_SECRET]).user_id == "person-1"
    assert _invalid(_token(secret="someone-else-" + "s" * 32), [SECRET, OLD_SECRET]) == "InvalidSignatureError"


def test_only_a_bad_signature_moves_on_to_the_next_secret():
    expired = _token(secret=OLD_SECRET, exp=int(time.time()) - 120)

    # The newest secret fails on the signature, the older one on the time: no further.
    assert _invalid(expired, [SECRET, OLD_SECRET, "never-reached"]) == "ExpiredSignatureError"


def test_the_algorithm_is_never_read_from_the_token():
    unsigned = jwt.encode({"sub": "person-1"}, None, algorithm="none")

    assert _invalid(unsigned) == "InvalidAlgorithmError"
    assert _invalid(_token(secret=SECRET * 2, algorithm="HS512")) == "InvalidAlgorithmError"


@pytest.mark.parametrize("claim", ["exp", "iat", "sub", "aud", "iss"])
def test_every_required_claim_must_be_present(claim):
    assert _invalid(_token(drop=(claim,))) == "MissingRequiredClaimError"


def test_issuer_audience_and_times_are_checked():
    now = int(time.time())

    assert _invalid(_token(iss="someone-else")) == "InvalidIssuerError"
    assert _invalid(_token(aud="another-agent")) == "InvalidAudienceError"
    assert _invalid(_token(exp=now - 120)) == "ExpiredSignatureError"
    # Thirty seconds of skew is allowed.
    assert _check().verify(_token(exp=now - 10), [SECRET]).user_id == "person-1"
    assert _check().verify(_token(iat=now + 10), [SECRET]).user_id == "person-1"


def test_a_token_needs_a_person_and_a_known_scope():
    assert _invalid(_token(sub="")) == "no identity"
    assert _invalid(_token(scope="admin")) == "unknown scope"
    assert _invalid(_token(drop=("scope",))) == "unknown scope"
    assert _invalid(_token(), check=_check(scopes=frozenset())) == "unknown scope"


def test_errors_never_carry_the_token():
    raw = _token(exp=int(time.time()) - 120)

    message = _invalid(raw)

    assert raw not in message and "person-1" not in message
    assert _invalid("garbage") == "DecodeError"


def test_read_claims_may_refuse_the_token_itself():
    def strict(user_id, scope, claims):
        raise InvalidToken("no team")

    check = TokenCheck(issuer=ISSUER, audience=AUDIENCE, scopes=frozenset({"chat"}), read_claims=strict)

    assert _invalid(_token(), check=check) == "no team"


@pytest.mark.parametrize(("issuer", "audience"), [("", AUDIENCE), (ISSUER, "")])
def test_an_empty_issuer_or_audience_is_refused_when_the_check_is_built(issuer, audience):
    with pytest.raises(ValueError):
        TokenCheck(issuer=issuer, audience=audience, scopes=frozenset({"chat"}), read_claims=_read_claims)


# --- TokenGate -----------------------------------------------------------------------


async def _echo(request: Request) -> JSONResponse:
    body = await request.body()
    return JSONResponse({"body": body.decode(), "length": request.headers.get("content-length")})


SERVICE = Starlette(routes=[
    Route("/health", _echo, methods=["GET"]),
    Route("/run", _echo, methods=["POST"]),
    Route("/sessions/{rest:path}", _echo, methods=["GET", "POST"]),
])


def _bind(caller: Caller, body: bytes) -> bytes:
    value = json.loads(body)
    if value.get("user_id") not in (None, caller.user_id):
        raise Refused(403, "wrong_user")
    return json.dumps({**value, "user_id": caller.user_id}).encode()


def _gate(**overrides) -> TokenGate:
    settings = dict(
        secrets=[SECRET],
        max_body_bytes=200,
        verify=_check().verify,
        allows=lambda caller, method, path: not path.startswith("/sessions/admin"),
        carries_body=lambda path: path == "/run",
        bind_body=_bind,
        open_paths=frozenset({"/health"}),
    )
    return TokenGate(SERVICE, **{**settings, **overrides})


def _client(gate: TokenGate | None = None) -> TestClient:
    return TestClient(gate or _gate())


def _auth(token: str | None = None) -> dict[str, str]:
    return {"Authorization": f"Bearer {token or _token()}"}


def test_an_open_path_needs_no_token():
    assert _client().get("/health").status_code == 200


def test_every_other_path_needs_a_valid_bearer_token():
    client = _client()

    assert client.get("/sessions/x").status_code == 401
    assert client.get("/sessions/x", headers={"Authorization": _token()}).status_code == 401
    answer = client.get("/sessions/x", headers=_auth(_token(secret="forged-" + "f" * 32)))
    assert (answer.status_code, answer.json()) == (401, {"error": "unauthorized"})
    assert client.get("/sessions/x", headers=_auth()).status_code == 200


def test_a_valid_token_the_product_doesnt_allow_is_forbidden():
    answer = _client().get("/sessions/admin/x", headers=_auth())

    assert (answer.status_code, answer.json()) == (403, {"error": "forbidden"})


def test_a_bound_body_is_rewritten_and_its_length_set_to_match():
    answer = _client().post("/run", headers=_auth(), content=b'{"text": "hi"}')

    assert answer.status_code == 200
    passed = answer.json()
    assert json.loads(passed["body"]) == {"text": "hi", "user_id": "person-1"}
    assert passed["length"] == str(len(passed["body"]))


def test_bind_body_can_refuse_with_its_own_status_and_code():
    answer = _client().post("/run", headers=_auth(), content=b'{"user_id": "person-2"}')

    assert (answer.status_code, answer.json()) == (403, {"error": "wrong_user"})


def test_a_body_over_the_limit_is_refused():
    answer = _client().post("/run", headers=_auth(), content=b'{"text": "' + b"x" * 300 + b'"}')

    assert (answer.status_code, answer.json()) == (413, {"error": "body_too_large"})


def test_a_path_that_carries_no_body_is_passed_through_untouched():
    answer = _client().post("/sessions/x", headers=_auth(), content=b"x" * 500)

    assert answer.json()["body"] == "x" * 500


def test_websockets_are_always_closed():
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "websocket.connect"}

    scope = {"type": "websocket", "path": "/health", "headers": [(b"authorization", f"Bearer {_token()}".encode())]}
    asyncio.run(_gate()(scope, receive, send))

    assert sent == [{"type": "websocket.close", "code": 1008}]


def test_a_call_the_service_makes_to_itself_passes_with_no_token():
    client = TestClient(internal_caller(_gate()))

    assert client.get("/sessions/admin/x").status_code == 200


# --- bodies read through ASGI directly -----------------------------------------------


class Channel:
    """The request side of one call: chunks, then whatever comes after the body."""

    def __init__(self, chunks: list[bytes], after: dict | None = None) -> None:
        self.messages = [
            {"type": "http.request", "body": chunk, "more_body": i < len(chunks) - 1} for i, chunk in enumerate(chunks)
        ]
        self.after = after or {"type": "http.disconnect"}
        self.read = 0

    async def __call__(self) -> dict:
        if self.read < len(self.messages):
            self.read += 1
            return self.messages[self.read - 1]
        return self.after


def _call(gate, chunks: list[bytes], length: int | None = None, after: dict | None = None):
    headers = [(b"authorization", f"Bearer {_token()}".encode())]
    if length is not None:
        headers.append((b"content-length", str(length).encode()))
    scope = {"type": "http", "method": "POST", "path": "/run", "headers": headers, "query_string": b""}
    channel, sent = Channel(chunks, after), []

    async def send(message):
        sent.append(message)

    asyncio.run(gate(scope, channel, send))
    return channel, sent


def _status(sent) -> int:
    return next(m["status"] for m in sent if m["type"] == "http.response.start")


def test_a_declared_length_over_the_limit_is_refused_before_a_byte_is_read():
    channel, sent = _call(_gate(), [b"x" * 100, b"x" * 200], length=300)

    assert _status(sent) == 413
    assert channel.read == 0


def test_a_body_without_a_declared_length_is_refused_once_it_passes_the_limit():
    channel, sent = _call(_gate(), [b"x" * 150, b"x" * 100, b"x" * 100])

    assert _status(sent) == 413
    assert channel.read == 2


def test_after_the_body_the_app_reads_the_real_channel():
    seen = []

    async def app(scope, receive, send):
        seen.append(await receive())
        seen.append(await receive())
        await JSONResponse({})(scope, receive, send)

    _call(TokenGate(app, **_gate_settings()), [b'{"a":', b" 1}"])

    assert seen[0]["body"] == b'{"a": 1, "user_id": "person-1"}'
    assert seen[1] == {"type": "http.disconnect"}


def _gate_settings() -> dict:
    gate = _gate()
    return dict(
        secrets=gate.secrets, max_body_bytes=gate.max_body_bytes, verify=_check().verify,
        allows=lambda *args: True, carries_body=lambda path: path == "/run", bind_body=_bind,
    )


def test_a_caller_who_leaves_mid_body_gets_nothing_and_the_app_is_not_called():
    called = []

    async def app(scope, receive, send):
        called.append(scope)

    channel = Channel([b"x"])
    channel.messages[0]["more_body"] = True
    gate = TokenGate(app, **_gate_settings())
    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/run", "query_string": b"",
             "headers": [(b"authorization", f"Bearer {_token()}".encode())]}
    asyncio.run(gate(scope, channel, send))

    assert called == [] and sent == []


def test_lifespan_passes_through():
    seen = []

    async def app(scope, receive, send):
        seen.append(scope["type"])

    asyncio.run(TokenGate(app, **_gate_settings())({"type": "lifespan"}, None, None))

    assert seen == ["lifespan"]


# --- logs ----------------------------------------------------------------------------


def test_a_refusals_log_names_only_the_method_and_a_plain_first_segment(caplog):
    client = _client()

    with caplog.at_level(logging.WARNING, logger="harness.auth.middleware"):
        client.get("/sessions/person-secret-id/x")
        client.get("/sess%20ions/x")
        client.get("/sessions/admin/private", headers=_auth())

    lines = [record.getMessage() for record in caplog.records]
    assert lines[0] == "refused GET /sessions: DecodeError"
    assert lines[1] == "refused GET /?: DecodeError"
    assert lines[2] == "refused GET /sessions for this token"
    assert not any("person-secret-id" in line or "private" in line for line in lines)


def test_refusals_without_a_valid_token_are_capped_and_counted(caplog):
    now = [0.0]
    gate = _gate()
    gate.anonymous = RefusalLog(logging.getLogger("harness.auth.middleware"), clock=lambda: now[0])
    client = _client(gate)

    with caplog.at_level(logging.WARNING, logger="harness.auth.middleware"):
        for _ in range(25):
            client.get("/sessions/x")
        for _ in range(3):
            client.get("/sessions/admin/x", headers=_auth())
        now[0] = 61.0
        client.get("/sessions/x")

    lines = [record.getMessage() for record in caplog.records]
    assert sum(line.endswith("DecodeError") for line in lines[:23]) == 20
    # Refusals of a valid token are logged every time, whatever the cap.
    assert lines.count("refused GET /sessions for this token") == 3
    assert lines[-2] == "5 more refused requests went unlogged in the minute before"
    assert lines[-1].endswith("DecodeError")
