"""The assistant over HTTP against the sample dataset, for trying the API or building a UI.

    uv run procure-sample-server          # http://127.0.0.1:8201

Not a production entry point. It plays the platform gateway: sign-in and session calls
and every platform read are answered from the sample dataset, and /api/assistant/** is
routed to the real application. Only the language model is real (OPENAI_API_KEY in
`.env`). Sign in as `qs`, `procurement` or `admin`; any password is accepted.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import uvicorn
from starlette.requests import Request
from starlette.responses import Response

from ..api import Services, create_app
from ..auth import GATEWAY_KEY_HEADER
from ..config import get_settings
from ..evals.simulated import CSRF
from ..gateway import GatewayClient
from ..store import Store
from .platform import USERS, SamplePlatform

PORT = 8201
ORIGIN = f"http://127.0.0.1:{PORT}"
KEY = "sample-gateway-key-not-a-secret"
# A cookie name of its own: browsers share cookies across localhost ports.
COOKIE = "SAMPLESESSION"


class SignInPlatform(SamplePlatform):
    cookie_name = COOKIE

    def handler(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/authentication/login":
            try:
                name = str(json.loads(request.content or b"{}").get("username", "")).strip().lower()
            except ValueError:
                name = ""
            if name not in USERS:
                return httpx.Response(401, json={"message": f"Sign in as one of: {', '.join(sorted(USERS))}"})
            return httpx.Response(
                200, json={"authenticated": True, "csrfToken": CSRF, "user": self.sessions[f"{name}-session"]},
                headers={"set-cookie": f"{COOKIE}={name}-session; Path=/; HttpOnly; SameSite=Lax"})
        if request.url.path == "/api/session/logout":
            return httpx.Response(200, json={"authenticated": False},
                                  headers={"set-cookie": f"{COOKIE}=; Path=/; Max-Age=0"})
        return super().handler(request)


def build():
    platform = SignInPlatform()
    settings = get_settings().model_copy(update={
        "database_path": Path(":memory:"), "port": PORT, "public_origin": ORIGIN, "dev_origins": [],
        "allowed_hosts": ["127.0.0.1", "localhost"], "identity_cache_seconds": 0, "kb_enabled": False,
        "eureka_enabled": False, "session_cookie_names": [COOKIE], "gateway_shared_key": KEY,
    })
    services = Services(settings, gateway=GatewayClient(settings, transport=httpx.MockTransport(platform.handler)),
                        store=Store(settings.database_path))
    if services.models is None:
        raise SystemExit("No language model is configured: set OPENAI_API_KEY in .env")
    return gateway_in_front(create_app(settings, services), platform)


def gateway_in_front(app, platform):
    """Route as the gateway does: /api/assistant/** to the application with the key
    attached and the prefix removed, every other /api call to the sample platform."""
    key_header = GATEWAY_KEY_HEADER.encode()

    async def gateway(scope, receive, send):
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith("/api/"):
            return await app(scope, receive, send)
        if path.startswith("/api/assistant/"):
            headers = [(k, v) for k, v in scope["headers"] if k.lower() != key_header]
            routed = dict(scope, path=path[4:], raw_path=path[4:].encode(),
                          headers=[*headers, (key_header, KEY.encode())])
            return await app(routed, receive, send)   # passed straight on, so chat still streams
        request = Request(scope, receive)
        answer = platform.handler(httpx.Request(request.method, str(request.url), headers=request.headers.raw,
                                                content=await request.body()))
        response = Response(answer.content, status_code=answer.status_code,
                            media_type=answer.headers.get("content-type", "application/json"))
        for cookie in answer.headers.get_list("set-cookie"):
            response.headers.append("set-cookie", cookie)
        await response(scope, receive, send)

    return gateway


def main() -> None:
    print(f"\n  SAMPLE DATA: every project, vendor and figure served here is invented.\n  {ORIGIN}\n")
    uvicorn.run(build(), host="127.0.0.1", port=PORT, log_level="warning")


if __name__ == "__main__":
    main()
