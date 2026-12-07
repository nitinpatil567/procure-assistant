"""Identity.

Sign-in is owned by the platform gateway and its sign-in service, and the web interface
(a separate application) talks to the gateway only. This module does two things:

1. Refuses any request that did not come through the gateway.
2. Resolves who is calling an assistant endpoint by asking the gateway to describe
   the presented session, and verifies the CSRF token the gateway issued for it.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import time
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException, Request

from .config import Settings
from .gateway import GatewayClient, GatewayError, SessionCredentials, extract_session_cookie

logger = logging.getLogger(__name__)

GATEWAY_KEY_HEADER = "x-assistant-gateway-key"


def require_gateway(request: Request, settings: Settings) -> None:
    """Refuse a request that did not come through the platform gateway.

    The gateway owns the session: its absolute and idle timeouts, the CSRF check and the
    per-user throttle all run there. The key it attaches is the proof a request passed
    them. A browser cannot supply it, and the gateway overwrites any value a caller sends.
    """
    expected = settings.gateway_shared_key
    if not expected:
        return
    supplied = request.headers.get(GATEWAY_KEY_HEADER) or ""
    if not hmac.compare_digest(expected.encode(), supplied.encode()):
        raise HTTPException(status_code=403, detail="This endpoint is reached through the platform gateway.")


@dataclass(frozen=True)
class Identity:
    user_id: str
    name: str
    email: str | None
    permissions: frozenset[str]
    creds: SessionCredentials

    def has_any(self, slugs: list[str]) -> bool:
        return bool(self.permissions.intersection(slugs))


def parse_permissions(raw: Any) -> frozenset[str]:
    """Permissions arrive as slugs or as Spring `{"authority": slug}` objects."""
    slugs: set[str] = set()
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                slugs.add(item)
            elif isinstance(item, dict) and isinstance(item.get("authority"), str):
                slugs.add(item["authority"])
    return frozenset(s.strip() for s in slugs if s and s.strip())


class IdentityResolver:
    def __init__(self, settings: Settings, gateway: GatewayClient) -> None:
        self._settings = settings
        self._gateway = gateway
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    @staticmethod
    def _key(cookie_header: str) -> str:
        return hashlib.sha256(cookie_header.encode()).hexdigest()

    def forget(self, cookie_header: str) -> None:
        if cookie_header:
            self._cache.pop(self._key(cookie_header), None)

    async def _profile(self, cookie_header: str) -> dict[str, Any]:
        key = self._key(cookie_header)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached and now - cached[0] < self._settings.identity_cache_seconds:
            return cached[1]
        response = await self._gateway.raw("GET", "/api/session", SessionCredentials(cookie_header))
        if response.status_code != 200:
            raise HTTPException(status_code=503, detail="Platform sign-in service is unavailable.")
        profile = response.json()
        if len(self._cache) > 5000:  # bounded; entries are cheap to rebuild
            self._cache.clear()
        if profile.get("authenticated"):
            self._cache[key] = (now, profile)
        return profile

    async def resolve(self, request: Request) -> Identity:
        cookie_header = extract_session_cookie(request.cookies, self._settings.session_cookie_names)
        if not cookie_header:
            raise HTTPException(status_code=401, detail="Sign in required.")
        try:
            profile = await self._profile(cookie_header)
        except GatewayError as exc:
            raise HTTPException(status_code=503, detail=exc.user_message) from exc
        if not profile.get("authenticated") or not isinstance(profile.get("user"), dict):
            self.forget(cookie_header)
            raise HTTPException(status_code=401, detail="Sign in required.")

        expected = profile.get("csrfToken") or ""
        supplied = request.headers.get("x-csrf-token") or ""
        if not expected or not hmac.compare_digest(expected.encode(), supplied.encode()):
            raise HTTPException(status_code=403, detail="Session check failed; reload the page.")

        user = profile["user"]
        user_id = user.get("userId")
        if user_id is None:
            raise HTTPException(status_code=401, detail="Sign in required.")
        attrs = user.get("userAttributes") if isinstance(user.get("userAttributes"), dict) else {}
        return Identity(
            user_id=str(user_id),
            name=str(user.get("userName") or "").strip() or "Platform user",
            email=attrs.get("email") if isinstance(attrs.get("email"), str) else None,
            permissions=parse_permissions(user.get("permissions")),
            creds=SessionCredentials(cookie_header, expected),
        )
