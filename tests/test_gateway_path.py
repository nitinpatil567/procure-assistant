"""Assistant requests travel browser -> platform gateway -> assistant.

The gateway is simulated: it checks the session as the real one does, attaches its key,
and routes /api/assistant/** to the application with the session it verified. The
application itself serves nothing to a browser directly.
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import httpx
import pytest

from procure_assistant.api import Services, create_app
from procure_assistant.auth import GATEWAY_KEY_HEADER
from procure_assistant.config import LOCAL_GATEWAY_KEY, Settings
from procure_assistant.gateway import GatewayClient
from procure_assistant.store import Store

from conftest import CSRF, FakeModels, auth, parse_sse, text_chunk

KEY = "k" * 32


class GatewayInFront(httpx.AsyncBaseTransport):
    def __init__(self, platform, key: str) -> None:
        self.platform, self.key, self.app = platform, key, None
        self.routed: list[httpx.Request] = []
        #: What the web interface uses: a client whose requests go to the gateway.
        self.browser = httpx.AsyncClient(transport=self, base_url="http://gateway.test")

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if not path.startswith("/api/assistant/"):
            return self.platform.handler(request)
        self.routed.append(request)
        if self.platform.sessions.get(self.platform._session(request) or "") is None:
            return httpx.Response(401, json={"message": "Sign in required"})
        if request.headers.get("x-csrf-token") != CSRF:
            return httpx.Response(403, json={"message": "Session check failed; reload the page"})
        headers = {k: v for k, v in request.headers.items()
                   if k.lower() not in {"host", "authorization", GATEWAY_KEY_HEADER, "content-length"}}
        headers[GATEWAY_KEY_HEADER] = self.key
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url="http://127.0.0.1:8200") as inner:
            answer = await inner.request(request.method, path.removeprefix("/api"), headers=headers,
                                         params=request.url.params, content=await request.aread())
        return httpx.Response(answer.status_code, content=answer.content,
                              headers={"content-type": answer.headers.get("content-type", "application/json")})


@asynccontextmanager
async def behind_gateway(settings: Settings, platform, models=None, key: str = KEY):
    settings = settings.model_copy(update={"gateway_shared_key": key})
    front = GatewayInFront(platform, key)
    services = Services(settings, gateway=GatewayClient(settings, transport=front), models=models,
                        store=Store(settings.database_path))
    app = create_app(settings, services)
    front.app = app
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            yield http, front, services


async def test_assistant_endpoints_refuse_a_request_that_skipped_the_gateway(settings, platform):
    async with behind_gateway(settings, platform, FakeModels(lambda *a: [text_chunk("Hello.")])) as (http, front, _):
        signed_in = auth("qs-session")
        assert (await http.get("/assistant/config", **signed_in)).status_code == 403
        assert (await http.get("/assistant/conversations", **signed_in)).status_code == 403
        chat = await http.post("/assistant/chat", json={"message": "hello"}, **signed_in)
        assert chat.status_code == 403 and "gateway" in chat.json()["detail"]
        guessed = {**signed_in["headers"], GATEWAY_KEY_HEADER: "x" * 32}
        assert (await http.get("/assistant/config", cookies=signed_in["cookies"], headers=guessed)).status_code == 403
        assert front.routed == []
        # Nothing about a user is behind the health check.
        assert (await http.get("/assistant/health")).status_code == 200


async def test_a_request_through_the_gateway_is_served_as_the_signed_in_user(settings, platform):
    async with behind_gateway(settings, platform) as (_, front, __):
        response = await front.browser.get("/api/assistant/config", **auth("qs-session"))
        assert response.status_code == 200 and response.json()["user"]["name"] == "Asha QS"
        assert front.routed[0].url.path == "/api/assistant/config"


async def test_chat_streams_through_the_gateway(settings, platform):
    async with behind_gateway(settings, platform, FakeModels(lambda *a: [text_chunk("Hello there.")])) as (_, front, services):
        signed_in, browser = auth("qs-session"), front.browser
        response = await browser.post("/api/assistant/chat", json={"message": "hello"}, **signed_in)
        assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
        events = parse_sse(response.text)
        assert events[0]["type"] == "meta" and events[-1]["type"] == "done"
        listed = (await browser.get("/api/assistant/conversations", **signed_in)).json()["conversations"]
        assert len(listed) == 1
        renamed = await browser.patch(f"/api/assistant/conversations/{listed[0]['id']}", json={"title": "Renamed"}, **signed_in)
        assert renamed.status_code == 200
        deleted = await browser.delete(f"/api/assistant/conversations/{listed[0]['id']}", **signed_in)
        assert deleted.status_code == 200 and (await services.store.list_conversations("11")) == []


async def test_an_ended_session_is_refused_even_with_the_gateway_key(settings, platform):
    """Defence in depth: the application re-checks the session the gateway forwarded."""
    async with behind_gateway(settings, platform) as (http, _, __):
        routed = {GATEWAY_KEY_HEADER: KEY}
        gone = await http.get("/assistant/config", cookies={"PLATFORMSESSION": "timed-out"}, headers={**routed, "X-CSRF-Token": CSRF})
        assert gone.status_code == 401
        stale = await http.get("/assistant/config", cookies={"PLATFORMSESSION": "qs-session"}, headers=routed)
        assert stale.status_code == 403 and "Session check failed" in stale.json()["detail"]
        anonymous = await http.post("/assistant/chat", json={"message": "hello"}, headers=routed)
        assert anonymous.status_code == 401


def test_production_requires_a_private_gateway_key():
    base = dict(_env_file=None, app_env="production", public_origin="https://assistant.example.test", dev_origins=[])
    for key in ("", "short", LOCAL_GATEWAY_KEY):
        with pytest.raises(ValueError):
            Settings(**base, gateway_shared_key=key)
    assert Settings(**base, gateway_shared_key=KEY).gateway_shared_key == KEY
    assert any("GATEWAY_SHARED_KEY" in w for w in Settings(_env_file=None).security_warnings())


# ── Running as a platform microservice ────────────────────────────────────────────

class FakeEureka:
    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.known = False
        self.down = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.down:
            raise httpx.ConnectError("refused")
        if request.method == "POST":
            self.known = True
            return httpx.Response(204)
        if request.method == "PUT":
            return httpx.Response(200 if self.known else 404)
        self.known = False
        return httpx.Response(200)


async def test_the_service_registers_renews_and_leaves_the_discovery_server(settings, caplog):
    import json
    import logging

    from procure_assistant.discovery import EurekaRegistration

    eureka = FakeEureka()
    configured = settings.model_copy(update={"eureka_url": "http://registrar:s3cret-value@discovery.test:8761/eureka/"})
    registration = EurekaRegistration(configured, transport=httpx.MockTransport(eureka.handler))
    with caplog.at_level(logging.INFO):
        assert await registration.beat() and registration.registered
        register = eureka.calls[0]
        assert register.method == "POST" and str(register.url) == "http://discovery.test:8761/eureka/apps/ASSISTANT-SERVICE"
        assert register.headers["authorization"].startswith("Basic ")
        instance = json.loads(register.content)["instance"]
        assert instance["vipAddress"] == "assistant-service" and instance["port"] == {"$": 8200, "@enabled": "true"}
        assert instance["healthCheckUrl"] == "http://127.0.0.1:8200/assistant/health"

        assert await registration.beat()
        assert eureka.calls[1].method == "PUT" and eureka.calls[1].url.path.endswith("/assistant-service:127.0.0.1:8200")

        eureka.known = False  # the discovery server restarted and lost its registry
        assert await registration.beat() and [c.method for c in eureka.calls[2:]] == ["PUT", "POST"]

        eureka.down = True    # unreachable: the assistant keeps serving and retries
        assert not await registration.beat() and not registration.registered
        eureka.down = False
        assert await registration.beat()

        await registration.stop()
        assert eureka.calls[-1].method == "DELETE" and not eureka.known
    assert "s3cret-value" not in caplog.text and "registrar" not in caplog.text


async def test_the_service_answers_the_gateway_and_serves_nothing_to_a_browser(settings, platform):
    internal = settings.model_copy(update={"gateway_shared_key": KEY})
    services = Services(internal, gateway=GatewayClient(internal, transport=httpx.MockTransport(platform.handler)),
                        store=Store(internal.database_path))
    app = create_app(internal, services)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            signed_in = auth("qs-session")
            # No web interface and no sign-in routes: a browser has nothing to talk to here.
            for path in ("/", "/api/session", "/api/assistant/config", "/index.html"):
                assert (await http.get(path)).status_code == 404
            assert (await http.post("/api/authentication/login", json={}, headers={"X-CSRF-Token": CSRF})).status_code == 404
            assert (await http.get("/assistant/health")).status_code == 200
            assert (await http.get("/assistant/config", **signed_in)).status_code == 403
            routed = {**signed_in["headers"], GATEWAY_KEY_HEADER: KEY}
            served = await http.get("/assistant/config", cookies=signed_in["cookies"], headers=routed)
            assert served.status_code == 200 and served.json()["user"]["name"] == "Asha QS"
