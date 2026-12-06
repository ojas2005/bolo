import time
from collections.abc import AsyncIterator

import httpx
import jwt
import pytest

from bolo.shop.app import create_app


@pytest.fixture
async def client(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    monkeypatch.setenv("BOLO_LIVEKIT_URL", "ws://localhost:7880")
    monkeypatch.setenv("BOLO_LIVEKIT_API_KEY", "devkey")
    monkeypatch.setenv("BOLO_LIVEKIT_API_SECRET", "secret")
    # No lifespan: token issuance needs neither Postgres nor a running LiveKit server.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(api_token="test-token")),
        base_url="http://shop",
    ) as client:
        yield client


async def test_token_requires_auth(client: httpx.AsyncClient) -> None:
    assert (await client.post("/livekit/token", json={"room": "test"})).status_code == 401


@pytest.mark.parametrize("auth", ["cookie", "bearer"])
async def test_token_grants(client: httpx.AsyncClient, auth: str) -> None:
    if auth == "cookie":
        assert (await client.post("/auth/login", json={"token": "test-token"})).status_code == 204
    else:
        client.headers["Authorization"] = "Bearer test-token"
    before = int(time.time())
    response = await client.post("/livekit/token", json={"room": "test-room"})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    claims = jwt.decode(data["token"], "secret", algorithms=["HS256"], issuer="devkey")
    assert data["url"] == "ws://localhost:7880"
    assert data["room"] == "test-room"
    assert claims["sub"] == data["identity"]
    assert data["identity"].startswith("caller-")
    assert before + 3600 <= claims["exp"] <= int(time.time()) + 3600
    assert claims["nbf"] <= int(time.time())
    assert claims["video"] == {
        "roomJoin": True,
        "room": "test-room",
        "canPublish": True,
        "canSubscribe": True,
        "canPublishData": False,
    }
    another = await client.post("/livekit/token", json={"room": "test-room"})
    assert another.json()["identity"] != data["identity"]


@pytest.mark.parametrize(
    "room", ["", "a" * 65, "../test", "A", "has space", "a--b", "-a", "a-", "a\n"]
)
async def test_bad_room(client: httpx.AsyncClient, room: str) -> None:
    client.headers["Authorization"] = "Bearer test-token"
    assert (await client.post("/livekit/token", json={"room": room})).status_code == 422


@pytest.mark.parametrize("missing", ["URL", "API_KEY", "API_SECRET"])
async def test_unconfigured(monkeypatch: pytest.MonkeyPatch, missing: str) -> None:
    for key, value in [
        ("URL", "ws://localhost:7880"),
        ("API_KEY", "devkey"),
        ("API_SECRET", "secret"),
    ]:
        monkeypatch.setenv(f"BOLO_LIVEKIT_{key}", "" if key == missing else value)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app(api_token="test-token")),
        base_url="http://shop",
        headers={"Authorization": "Bearer test-token"},
    ) as client:
        response = await client.post("/livekit/token", json={"room": "test"})
    assert response.status_code == 503
    assert "LiveKit is not configured" in response.json()["detail"]


async def test_call_page_and_vendored_sdk(client: httpx.AsyncClient) -> None:
    page = await client.get("/dashboard/call.html")
    assert page.status_code == 200
    assert "./vendor/livekit-client-2.26.2.umd.js" in page.text
    assert (await client.get("/dashboard/vendor/livekit-client-2.26.2.umd.js")).status_code == 200
    assert (await client.get("/dashboard/vendor/livekit-client-LICENSE")).status_code == 200
