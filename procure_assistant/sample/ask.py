"""Ask the assistant a question against the sample dataset.

    uv run procure-ask "What is the estimate total for Meridian Tech Park?"
    uv run procure-ask --as procurement "Which PRs on Meridian Tech Park have no PO yet?"

The real application runs in-process (routing, agents, tools, guardrails, the chat
endpoint) with `SamplePlatform` in place of the platform gateway. Only the language
model is real, so OPENAI_API_KEY must be set in `.env`. Nothing is written to disk.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

from ..api import Services, create_app
from ..auth import Identity
from ..config import Settings, get_settings
from ..evals.simulated import COOKIE, CSRF
from ..gateway import GatewayClient, SessionCredentials
from ..store import Store
from .platform import USERS, SamplePlatform

_ORIGIN = "http://sample.local"


class _SignedInAs:
    """Stands in for sign-in: the sample user is chosen on the command line."""

    def __init__(self) -> None:
        self.identity: Identity | None = None

    async def resolve(self, request: Any) -> Identity:
        assert self.identity is not None
        return self.identity

    def forget(self, cookie_header: str) -> None:
        return None


def sample_settings(base: Settings | None = None) -> Settings:
    """The configured settings, pointed at the sample platform and an in-memory database."""
    return (base or get_settings()).model_copy(update={
        "database_path": Path(":memory:"), "public_origin": _ORIGIN, "dev_origins": [],
        "allowed_hosts": ["sample.local"], "kb_enabled": False, "identity_cache_seconds": 0,
        "eureka_enabled": False, "daily_token_budget_per_user": 0, "rate_limit_per_minute": 10_000,
        "rate_limit_per_day": 100_000,
        # The application is called in-process; there is no gateway in front of it.
        "gateway_shared_key": "",
    })


async def ask_all(questions: list[dict[str, str]], *, settings: Settings | None = None,
                  models: Any = None) -> list[dict[str, Any]]:
    """Run each {"question", "as", "agent"} as its own conversation and return what happened."""
    settings = sample_settings(settings)
    platform = SamplePlatform()
    gateway = GatewayClient(settings, transport=httpx.MockTransport(platform.handler))
    services = Services(settings, gateway=gateway, models=models, store=Store(settings.database_path))
    if services.models is None:
        raise RuntimeError("No language model is configured: set OPENAI_API_KEY in .env")
    resolver = _SignedInAs()
    services.resolver = resolver  # type: ignore[assignment]
    app = create_app(settings, services)
    results = []
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=_ORIGIN, timeout=None) as http:
            for item in questions:
                user = item.get("as", "admin")
                user_id, permissions, name = USERS[user]
                resolver.identity = Identity(
                    user_id=str(user_id), name=name, email=None, permissions=frozenset(permissions),
                    creds=SessionCredentials(f"{COOKIE}={user}-session", CSRF))
                results.append(await _ask(http, item["question"], user, item.get("agent", "auto")))
    return results


async def _ask(http: httpx.AsyncClient, question: str, user: str, agent: str) -> dict[str, Any]:
    seen: dict[str, Any] = {"question": question, "as": user, "answer": "", "agents": [], "tools": [],
                            "sources": [], "notices": [], "error": None, "tokens": 0, "seconds": None}
    response = await http.post("/assistant/chat", json={"message": question, "agent": agent},
                               headers={"Origin": _ORIGIN})
    if response.status_code != 200:
        seen["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
        return seen
    parts: list[str] = []
    for line in response.text.splitlines():
        if not line.startswith("data: "):
            continue
        event = json.loads(line[6:])
        kind = event["type"]
        if kind == "token":
            parts.append(event["text"])
        elif kind == "answer_reset":
            parts.clear()
        elif kind == "route":
            seen["agents"] = event["agents"]
        elif kind == "tool_start":
            seen["tools"].append(event["tool"])
        elif kind == "notice":
            seen["notices"].append(event.get("message") or event.get("code"))
        elif kind == "error":
            seen["error"] = event.get("message")
        elif kind == "done":
            meta = event.get("meta") or {}
            usage = meta.get("usage") or {}
            seen["tokens"] = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
            seen["seconds"] = round(usage.get("duration_ms", 0) / 1000, 1)
            seen["sources"] = list(dict.fromkeys(s.get("label") for s in meta.get("sources") or [] if s.get("label")))
    seen["answer"] = "".join(parts).strip()
    return seen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="procure-ask", description="Ask the assistant about the sample data.")
    parser.add_argument("question")
    parser.add_argument("--as", dest="user", choices=sorted(USERS), default="admin",
                        help="Sample user to ask as: qs and procurement each reach one agent, admin both.")
    parser.add_argument("--agent", choices=("auto", "qs", "procurement"), default="auto")
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(ask_all([{"question": args.question, "as": args.user, "agent": args.agent}]))[0]
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 2
    if result["error"]:
        print(f"Error: {result['error']}", file=sys.stderr)
    print(result["answer"])
    for notice in result["notices"]:
        print(f"\nNotice: {notice}")
    print(f"\n[agents: {', '.join(result['agents']) or 'none'} | tools: {', '.join(result['tools']) or 'none'} "
          f"| {result['tokens']:,} tokens | {result['seconds']} s]")
    print("[sample data: every project, vendor and figure is invented]")
    return 1 if result["error"] else 0


if __name__ == "__main__":
    sys.exit(main())
