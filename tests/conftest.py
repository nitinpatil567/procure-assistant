"""Shared fakes: a scripted model gateway and an in-memory platform gateway.

No test calls a paid model or a real platform service. What these tests prove is the
service's own behaviour (routing, limits, isolation, read-only enforcement), not the
quality of a live model's answers.
"""

from __future__ import annotations

import json
from typing import Any, Callable

import httpx
import pytest
from langchain_core.messages import AIMessageChunk, SystemMessage, ToolMessage

from procure_assistant.api import Services, create_app
from procure_assistant.config import Settings
from procure_assistant.gateway import GatewayClient
from procure_assistant.llm import RouteDecision, Usage
from procure_assistant.store import Store
from procure_assistant.tools.common import reset_master_data_cache

from procure_assistant.evals.simulated import COOKIE, CSRF, SimulatedPlatform as FakePlatform  # noqa: E402,F401


def text_chunk(text: str) -> AIMessageChunk:
    return AIMessageChunk(content=text, usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})


def tool_chunk(*calls: tuple[str, dict[str, Any]]) -> AIMessageChunk:
    return AIMessageChunk(
        content="",
        tool_call_chunks=[
            {"name": name, "args": json.dumps(args), "id": f"call_{index}_{name}", "index": index}
            for index, (name, args) in enumerate(calls)
        ],
        usage_metadata={"input_tokens": 100, "output_tokens": 10, "total_tokens": 110},
    )


class FakeModels:
    """`responder(role, messages, tools)` returns the chunks one model call yields."""

    agent_model = "fake-model"

    def __init__(self, responder: Callable[..., list[AIMessageChunk]], route: list[str] | None = None):
        self.responder = responder
        self.route_to = route or ["qs"]
        self.route_calls = 0
        self.stream_calls: list[dict[str, Any]] = []
        self.fail_route = False

    async def route(self, messages):
        self.route_calls += 1
        if self.fail_route:
            from procure_assistant.llm import LLMError
            raise LLMError("down")
        return RouteDecision(reasoning="test route", agents=self.route_to), Usage("fake-router", 30, 5)

    async def stream(self, messages, tools, params):
        system = next((m.content for m in messages if isinstance(m, SystemMessage)), "")
        role = ("synthesizer" if "response editor" in system
                else "procurement" if "Procurement Agent for a project" in system else "qs")
        tool_results = [m for m in messages if isinstance(m, ToolMessage)]
        self.stream_calls.append({"role": role, "tools": [t["function"]["name"] for t in tools],
                                  "params": params, "messages": messages})
        for chunk in self.responder(role, messages, tools, tool_results):
            yield chunk


PROJECT = {"id": "p1", "name": "Orion Tower", "location": "Pune", "stage": "BOQ", "status": "BOQ",
           "currencyCode": "INR", "carpetArea": 42000, "publishedEstimationRevisionId": "r2",
           "projectDetails": {"id": "d1", "totalHeadCount": 380, "totalFloors": 3,
                              "floorNames": ["L1", "L2", "L3"]}}


@pytest.fixture
def platform() -> FakePlatform:
    reset_master_data_cache()
    fake = FakePlatform()
    fake.add_user("qs-session", 11, ["qs-manager"], "Asha QS")
    fake.add_user("proc-session", 22, ["procurement-manager"], "Ravi Proc")
    fake.add_user("both-session", 33, ["super-admin"], "Admin Both")
    fake.add_user("vendor-session", 44, ["vendor-admin"], "Vendor User")
    fake.routes.update({
        "/api/procurement/project": {"content": [{k: v for k, v in PROJECT.items() if k != "projectDetails"}],
                                     "totalElements": 1, "totalPages": 1, "number": 0, "last": True},
        "/api/procurement/project/project-with-details/p1": PROJECT,
        "/api/procurement/project/primary-details/p1": PROJECT,
        "/api/procurement/estimation/revision/list/p1": [
            {"id": "r1", "name": "R1", "status": "ARCHIVED"},
            {"id": "r2", "name": "R2", "status": "APPROVED"}],
        "/api/procurement/estimation/get-summary/r2": {"status": "ACTIVE", "parts": [
            {"name": "Civil", "total": 1200000.5, "totalSkus": 40, "items": [{"skuId": "s1", "quantity": 2}]},
            {"name": "MEP", "total": 800000.25, "totalSkus": 25, "items": []}]},
        "/api/procurement/package/get-pr/p1": {"content": [
            {"id": "k1", "name": "Flooring PR", "status": "PR", "total": 500000, "totalCogs": 420000,
             "sapPONumber": "4500001", "vendor": {"name": "Acme Floors"}},
            {"id": "k2", "name": "Lighting PR", "status": "FINANCE_APPROVAL_PENDING", "total": 300000,
             "totalCogs": 250000}], "totalElements": 2, "totalPages": 1, "number": 0, "last": True},
        "/api/catalogue/material-master/categories": [],
    })
    return fake


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None, database_path=":memory:", public_origin="http://testserver",
                    dev_origins=[], gateway_max_retries=1, identity_cache_seconds=0,
                    openai_api_key=None)


def make_client(settings: Settings, platform: FakePlatform, models: Any | None):
    gateway = GatewayClient(settings, transport=httpx.MockTransport(platform.handler))
    services = Services(settings, gateway=gateway, models=models, store=Store(settings.database_path))
    app = create_app(settings, services)
    return app, services


def auth(session: str) -> dict[str, Any]:
    return {"cookies": {COOKIE: session}, "headers": {"X-CSRF-Token": CSRF}}


def parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]
