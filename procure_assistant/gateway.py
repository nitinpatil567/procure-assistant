"""HTTP client for the platform API gateway.

The assistant never holds credentials or JWTs. Every call to the platform is made with the
signed-in user's own browser session (cookie + CSRF token), so the gateway and the
services behind it apply exactly the checks they apply to that user in the platform's web application.

Data access is deliberately limited to GET: the assistant is read-only.
"""

from __future__ import annotations

import asyncio
import json
import logging
from dataclasses import dataclass
from typing import Any, Mapping

import httpx

from .config import Settings

logger = logging.getLogger(__name__)

_RETRYABLE_STATUS = {502, 503, 504}


class GatewayError(Exception):
    """A platform call failed. `user_message` is safe to show to the model and the user."""

    def __init__(self, user_message: str, *, status: int | None = None) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.status = status


class SessionExpired(GatewayError):
    def __init__(self) -> None:
        super().__init__("Your platform session has expired. Please sign in again.", status=401)


class Forbidden(GatewayError):
    def __init__(self) -> None:
        super().__init__("Your platform account is not permitted to view this data.", status=403)


class NotFound(GatewayError):
    def __init__(self) -> None:
        super().__init__("No matching record was found in the platform.", status=404)


class Unavailable(GatewayError):
    def __init__(self, detail: str = "The platform did not respond in time.") -> None:
        super().__init__(f"{detail} Please try again shortly.", status=503)


@dataclass(frozen=True)
class SessionCredentials:
    """How a call to the gateway is authenticated.

    A person is represented by their browser session (cookie + CSRF token). The
    background indexer is a registered machine client and presents a bearer token.
    """

    cookie_header: str
    csrf_token: str | None = None
    bearer_token: str | None = None

    @property
    def present(self) -> bool:
        return bool(self.cookie_header or self.bearer_token)


def extract_session_cookie(cookies: Mapping[str, str], names: list[str]) -> str:
    """Build a Cookie header containing only the gateway session cookie.

    Nothing else the browser holds for this host is forwarded upstream.
    """
    for name in names:
        value = cookies.get(name)
        if value:
            return f"{name}={value}"
    return ""


class GatewayClient:
    """Shared connection pool; credentials are supplied per call."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        self._settings = settings
        self._client = httpx.AsyncClient(
            base_url=settings.gateway_url,
            timeout=httpx.Timeout(
                settings.gateway_timeout_seconds,
                connect=settings.gateway_connect_timeout_seconds,
            ),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
            follow_redirects=False,
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _headers(self, creds: SessionCredentials, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        headers = {"Accept": "application/json", "source": "procure-assistant"}
        if creds.cookie_header:
            headers["Cookie"] = creds.cookie_header
        if creds.csrf_token:
            headers["X-CSRF-Token"] = creds.csrf_token
        if creds.bearer_token:
            headers["Authorization"] = f"Bearer {creds.bearer_token}"
        if extra:
            headers.update(extra)
        return headers

    async def raw(
        self,
        method: str,
        path: str,
        creds: SessionCredentials,
        *,
        content: bytes | None = None,
        params: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response:
        """Single un-retried call, used by the sign-in proxy. Never raises on status."""
        try:
            return await self._client.request(
                method, path, content=content, params=params,
                headers=self._headers(creds, headers),
            )
        except httpx.TimeoutException as exc:
            raise Unavailable() from exc
        except httpx.HTTPError as exc:
            raise Unavailable("The platform could not be reached.") from exc

    async def get_json(
        self,
        path: str,
        creds: SessionCredentials,
        *,
        params: Mapping[str, Any] | None = None,
    ) -> Any:
        """Read-only GET with bounded retries and a response-size cap."""
        if not creds.present:
            raise SessionExpired()
        clean_params = {k: v for k, v in (params or {}).items() if v is not None}
        attempts = self._settings.gateway_max_retries + 1
        last_error: GatewayError = Unavailable()
        for attempt in range(attempts):
            try:
                return await self._get_once(path, creds, clean_params)
            except Unavailable as exc:
                last_error = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(0.3 * (2 ** attempt))
        raise last_error

    async def _get_once(self, path: str, creds: SessionCredentials, params: Mapping[str, Any]) -> Any:
        limit = self._settings.gateway_max_response_bytes
        try:
            async with self._client.stream(
                "GET", path, params=params, headers=self._headers(creds)
            ) as response:
                status = response.status_code
                if status in _RETRYABLE_STATUS:
                    raise Unavailable("The platform is temporarily unavailable.")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body.extend(chunk)
                    if len(body) > limit:
                        raise GatewayError(
                            "The platform response was too large to process. Narrow the request "
                            "to a specific project, package or revision.",
                            status=413,
                        )
        except httpx.TimeoutException as exc:
            raise Unavailable() from exc
        except httpx.HTTPError as exc:
            raise Unavailable("The platform could not be reached.") from exc

        if status == 401:
            raise SessionExpired()
        if status == 403:
            # The gateway answers 403 when the session/CSRF pairing is stale; the
            # services answer 403 for a real permission refusal.
            if b"Session check failed" in body:
                raise SessionExpired()
            raise Forbidden()
        if status == 404:
            raise NotFound()
        if status == 429:
            raise Unavailable("The platform is rate limiting requests.")
        if status >= 400:
            logger.warning("Platform GET %s failed with status %s", path, status)
            # The platform answers 500 for unknown ids and incomplete records, not only for faults.
            raise GatewayError(
                "The platform could not return this record. It may not exist, or may be incomplete."
                if status >= 500 else "The platform rejected this request.",
                status=status,
            )
        if not body:
            return None
        try:
            return json.loads(body)
        except ValueError:
            # A few legacy endpoints answer with a bare string or number.
            return body.decode("utf-8", errors="replace")
