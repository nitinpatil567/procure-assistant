"""Registration with the platform discovery server (Eureka).

The Java services register through Spring Cloud. This service does the same over
Eureka's REST interface, so the gateway can route to it by name (`lb://assistant-service`)
like any other platform microservice, with no fixed address in the gateway's configuration.

Registration is a convenience for routing, never a dependency for serving: if the
discovery server is down the assistant keeps running and retries.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import Settings

logger = logging.getLogger(__name__)


class EurekaRegistration:
    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None) -> None:
        parts = urlsplit(settings.eureka_url)
        # Credentials are taken out of the address so they can never appear in a log line.
        auth = (parts.username, parts.password or "") if parts.username else None
        host = parts.hostname or "localhost"
        base = urlunsplit((parts.scheme, f"{host}:{parts.port}" if parts.port else host,
                           parts.path.rstrip("/"), "", ""))
        self._client = httpx.AsyncClient(base_url=base, auth=auth, timeout=httpx.Timeout(5.0),
                                         transport=transport, headers={"Accept": "application/json"})
        self._app = settings.eureka_app_name.upper()
        self._name = settings.eureka_app_name.lower()
        self._host = settings.eureka_instance_host
        self._port = settings.port
        self._interval = settings.eureka_heartbeat_seconds
        self._instance_id = f"{self._name}:{self._host}:{self._port}"
        self._registered = False
        self._quiet_failures = 0  # consecutive failures already reported
        self._task: asyncio.Task[None] | None = None

    @property
    def registered(self) -> bool:
        return self._registered

    def _instance(self) -> dict[str, Any]:
        root = f"http://{self._host}:{self._port}"
        return {"instance": {
            "instanceId": self._instance_id, "app": self._app,
            "hostName": self._host, "ipAddr": self._host, "status": "UP",
            "port": {"$": self._port, "@enabled": "true"},
            "securePort": {"$": 443, "@enabled": "false"},
            "vipAddress": self._name, "secureVipAddress": self._name,
            "homePageUrl": f"{root}/", "statusPageUrl": f"{root}/assistant/health",
            "healthCheckUrl": f"{root}/assistant/health",
            "dataCenterInfo": {"@class": "com.netflix.appinfo.InstanceInfo$DefaultDataCenterInfo",
                               "name": "MyOwn"},
            # The server drops the instance if three heartbeats in a row are missed.
            "leaseInfo": {"renewalIntervalInSecs": self._interval, "durationInSecs": self._interval * 3},
            "metadata": {"runtime": "python"},
        }}

    async def beat(self) -> bool:
        """One cycle: register if needed, otherwise renew. Returns whether it succeeded."""
        try:
            if self._registered:
                response = await self._client.put(f"/apps/{self._app}/{self._instance_id}",
                                                  params={"status": "UP"})
                if response.status_code == 404:  # the server restarted and forgot this instance
                    self._registered = False
                elif response.status_code >= 400:
                    raise httpx.HTTPStatusError("renew failed", request=response.request, response=response)
            if not self._registered:
                response = await self._client.post(f"/apps/{self._app}", json=self._instance())
                if response.status_code >= 400:
                    raise httpx.HTTPStatusError("register failed", request=response.request, response=response)
                self._registered = True
                logger.info("Registered with the discovery server as %s", self._instance_id)
            return True
        except httpx.HTTPStatusError as exc:
            self._warn(f"status {exc.response.status_code}")
        except httpx.HTTPError as exc:
            self._warn(type(exc).__name__)
        return False

    def _warn(self, reason: str) -> None:
        if self._registered or self._quiet_failures == 0:
            logger.warning("Discovery server is not accepting this service (%s); retrying", reason)
        self._registered = False
        self._quiet_failures += 1

    async def _run(self) -> None:
        while True:
            if await self.beat():
                self._quiet_failures = 0
            await asyncio.sleep(self._interval)

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="eureka-registration")

    async def stop(self) -> None:
        """Deregister so the gateway stops routing here at once, not after the lease lapses."""
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
        if self._registered:
            try:
                await self._client.delete(f"/apps/{self._app}/{self._instance_id}")
            except httpx.HTTPError:
                pass
            self._registered = False
        await self._client.aclose()
