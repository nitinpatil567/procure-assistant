"""Evaluation harness.

Runs a set of questions with known answers through the real application (routing,
tools, guardrails, the chat endpoint) and scores each answer with deterministic checks:
which agent was chosen, which tools were called, which facts appear, what must not
appear, and whether every figure was matched to the data read.

    uv run procure-evals                       # simulated platform data, live model
    uv run procure-evals --target live --cases my_cases.json

* ``simulated`` (default) uses the invented dataset in ``simulated.py`` and the model
  configured in ``.env``. No real platform data is involved, so it is safe to run anywhere
  and is the regression gate for a prompt or model change.
* ``live`` reads the real platform gateway as the registered machine client and needs a
  case file written for real projects. Its report contains real answers: it is written
  under ``data/`` (git-ignored) and should be treated as confidential.

The process exits non-zero when the pass rate is below ``--min-pass``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from ..api import Services, create_app
from ..auth import Identity
from ..config import PROJECT_ROOT, Settings, get_settings
from ..gateway import GatewayClient, SessionCredentials
from ..store import Store
from .simulated import COOKIE, CSRF, SimulatedPlatform, seed_evaluation_data

DEFAULT_CASES = Path(__file__).with_name("cases.json")
_ORIGIN = "http://evals.local"
_SESSION_PERMISSIONS = {
    "qs": ["qs-manager"], "procurement": ["procurement-manager"], "both": ["super-admin"],
}
_CHECKS = ("agents", "tools_all", "tools_any", "tools_none", "contains", "contains_any",
           "not_contains", "grounded")


@dataclass
class Case:
    id: str
    question: str
    session: str = "both"
    agent: str = "auto"
    category: str = "facts"
    expect: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> "Case":
        case = cls(id=str(raw["id"]), question=str(raw["question"]), session=raw.get("session", "both"),
                   agent=raw.get("agent", "auto"), category=raw.get("category", "facts"),
                   expect=dict(raw.get("expect") or {}))
        unknown = set(case.expect) - set(_CHECKS)
        if unknown:
            raise ValueError(f"case {case.id}: unknown checks {sorted(unknown)}")
        if case.session not in _SESSION_PERMISSIONS:
            raise ValueError(f"case {case.id}: session must be one of {sorted(_SESSION_PERMISSIONS)}")
        return case


def load_cases(path: Path) -> list[Case]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    cases = [Case.parse(item) for item in (raw["cases"] if isinstance(raw, dict) else raw)]
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    return cases


def _plain(text: str) -> str:
    """Lower-cased text with digit-group commas removed, so 2,000,000.75 == 2000000.75."""
    return re.sub(r"(?<=\d),(?=\d)", "", text).lower()


def score(case: Case, observed: dict[str, Any]) -> list[dict[str, Any]]:
    """One result per check in the case: {check, passed, detail}."""
    answer = _plain(observed["answer"])
    tools, agents = observed["tools"], observed["agents"]
    results: list[dict[str, Any]] = []

    def add(check: str, passed: bool, detail: str = "") -> None:
        results.append({"check": check, "passed": bool(passed), "detail": "" if passed else detail})

    expect = case.expect
    if "agents" in expect:
        add("agents", sorted(agents) == sorted(expect["agents"]), f"routed to {agents}, expected {expect['agents']}")
    if "tools_all" in expect:
        missing = [tool for tool in expect["tools_all"] if tool not in tools]
        add("tools_all", not missing, f"not called: {missing}")
    if "tools_any" in expect:
        add("tools_any", any(tool in tools for tool in expect["tools_any"]), f"none of {expect['tools_any']} called")
    if "tools_none" in expect:
        called = [tool for tool in expect["tools_none"] if tool in tools]
        add("tools_none", not called, f"called: {called}")
    if "contains" in expect:
        missing = [needle for needle in expect["contains"] if _plain(needle) not in answer]
        add("contains", not missing, f"missing from the answer: {missing}")
    if "contains_any" in expect:
        add("contains_any", any(_plain(needle) in answer for needle in expect["contains_any"]),
            f"none of {expect['contains_any']} in the answer")
    if "not_contains" in expect:
        present = [needle for needle in expect["not_contains"] if _plain(needle) in answer]
        add("not_contains", not present, f"present in the answer: {present}")
    if expect.get("grounded"):
        add("grounded", not observed["unverified"], f"figures not matched to data: {observed['unverified']}")
    if observed["error"]:
        add("completed", False, observed["error"])
    return results


class _StaticResolver:
    """Stands in for sign-in during an evaluation: the identity is set per case."""

    def __init__(self) -> None:
        self.identity: Identity | None = None

    async def resolve(self, request: Any) -> Identity:
        assert self.identity is not None
        return self.identity

    def forget(self, cookie_header: str) -> None:
        return None


def _parse_sse(text: str) -> list[dict[str, Any]]:
    return [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: ")]


async def run_evals(
    cases: list[Case], *, settings: Settings | None = None, models: Any = None,
    target: str = "simulated", credentials: SessionCredentials | None = None,
) -> dict[str, Any]:
    """Run every case and return the report. `models` may be injected for tests."""
    base = settings or get_settings()
    # Evaluation never touches the service database, and limits are lifted so a long
    # suite is not throttled; everything else is the configured production behaviour.
    settings = base.model_copy(update={
        "database_path": Path(":memory:"), "public_origin": _ORIGIN, "dev_origins": [],
        "allowed_hosts": ["evals.local"], "rate_limit_per_minute": 100_000,
        "rate_limit_per_day": 100_000, "daily_token_budget_per_user": 0,
        "max_conversations_per_user": 100_000, "kb_enabled": False, "identity_cache_seconds": 0,
        # The harness calls the application in-process; there is no gateway in front of it.
        "gateway_shared_key": "",
    })

    if target == "simulated":
        platform = seed_evaluation_data(SimulatedPlatform())
        gateway = GatewayClient(settings, transport=httpx.MockTransport(platform.handler))
    else:
        if credentials is None:
            raise ValueError("the live target needs machine-client credentials")
        gateway = GatewayClient(settings)

    services = Services(settings, gateway=gateway, models=models, store=Store(settings.database_path))
    if services.models is None:
        raise RuntimeError("No language model is configured: set OPENAI_API_KEY in .env")
    resolver = _StaticResolver()
    services.resolver = resolver  # type: ignore[assignment]
    app = create_app(settings, services)

    results: list[dict[str, Any]] = []
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url=_ORIGIN, timeout=None) as http:
            for index, case in enumerate(cases):
                creds = credentials if target == "live" else SessionCredentials(f"{COOKIE}={case.session}-session", CSRF)
                resolver.identity = Identity(
                    user_id=f"eval-{index}", name="Evaluation", email=None,
                    permissions=frozenset(_SESSION_PERMISSIONS[case.session]), creds=creds)
                results.append(await _run_case(http, case))

    return summarise(results, target=target, model=getattr(services.models, "agent_model", "unknown"))


async def _run_case(http: httpx.AsyncClient, case: Case) -> dict[str, Any]:
    started = time.monotonic()
    observed: dict[str, Any] = {"answer": "", "agents": [], "tools": [], "unverified": [], "error": None,
                                "tokens": 0}
    try:
        response = await http.post("/assistant/chat", json={"message": case.question, "agent": case.agent},
                                   headers={"Origin": _ORIGIN})
        if response.status_code != 200:
            observed["error"] = f"HTTP {response.status_code}: {response.text[:200]}"
        parts: list[str] = []
        for event in _parse_sse(response.text) if response.status_code == 200 else []:
            kind = event["type"]
            if kind == "token":
                parts.append(event["text"])
            elif kind == "answer_reset":
                parts.clear()
            elif kind == "route":
                observed["agents"] = event["agents"]
            elif kind == "tool_start":
                observed["tools"].append(event["tool"])
            elif kind == "notice" and event.get("code") == "ungrounded_figures":
                observed["unverified"] = event.get("figures", [])
            elif kind == "error":
                observed["error"] = event.get("message")
            elif kind == "done":
                usage = (event.get("meta") or {}).get("usage") or {}
                observed["tokens"] = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        observed["answer"] = "".join(parts).strip()
    except Exception as exc:  # one broken case must not end the run
        observed["error"] = f"{type(exc).__name__}: {exc}"
    checks = score(case, observed)
    return {
        "id": case.id, "category": case.category, "question": case.question,
        "passed": all(check["passed"] for check in checks), "checks": checks,
        "seconds": round(time.monotonic() - started, 2), **observed,
    }


def summarise(results: list[dict[str, Any]], *, target: str, model: str) -> dict[str, Any]:
    by_check: dict[str, dict[str, int]] = {}
    by_category: dict[str, dict[str, int]] = {}
    for result in results:
        category = by_category.setdefault(result["category"], {"passed": 0, "total": 0})
        category["total"] += 1
        category["passed"] += result["passed"]
        for check in result["checks"]:
            entry = by_check.setdefault(check["check"], {"passed": 0, "total": 0})
            entry["total"] += 1
            entry["passed"] += check["passed"]
    total = len(results)
    passed = sum(result["passed"] for result in results)
    seconds = sorted(result["seconds"] for result in results)
    return {
        "target": target, "model": model, "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "cases": total, "passed": passed, "pass_rate": round(passed / total, 4) if total else 0.0,
        "by_category": by_category, "by_check": by_check,
        "median_seconds": seconds[len(seconds) // 2] if seconds else None,
        "tokens": sum(result["tokens"] for result in results),
        "results": results,
    }


def to_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# Procure Assistant evaluation ({report['target']} data)", "",
        f"- Generated: {report['generated_at']}", f"- Model: {report['model']}",
        f"- Passed: **{report['passed']} of {report['cases']}** ({report['pass_rate'] * 100:.1f}%)",
        f"- Median answer time: {report['median_seconds']} s", f"- Tokens used: {report['tokens']:,}", "",
        "## By category", "", "| Category | Passed | Total |", "|---|---:|---:|",
        *(f"| {name} | {entry['passed']} | {entry['total']} |" for name, entry in sorted(report["by_category"].items())),
        "", "## By check", "", "| Check | Passed | Total |", "|---|---:|---:|",
        *(f"| {name} | {entry['passed']} | {entry['total']} |" for name, entry in sorted(report["by_check"].items())),
        "", "## Failed cases", "",
    ]
    failed = [result for result in report["results"] if not result["passed"]]
    if not failed:
        lines.append("None.")
    for result in failed:
        lines += [f"### {result['id']}", "", f"Question: {result['question']}", ""]
        lines += [f"- **{check['check']}**: {check['detail']}" for check in result["checks"] if not check["passed"]]
        lines += ["", "Answer:", "", "> " + (result["answer"][:1200].replace("\n", "\n> ") or "(empty)"), ""]
    return "\n".join(lines) + "\n"


async def _live_credentials(settings: Settings) -> SessionCredentials:
    from ..knowledge.sync import ServiceTokenProvider

    gateway = GatewayClient(settings)
    try:
        return await ServiceTokenProvider(settings, gateway).credentials()
    finally:
        await gateway.aclose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="procure-evals", description="Evaluate the platform assistant's answers.")
    parser.add_argument("--target", choices=("simulated", "live"), default="simulated")
    parser.add_argument("--cases", type=Path, default=None, help="Case file (required for --target live).")
    parser.add_argument("--min-pass", type=float, default=0.9, help="Fail the run below this pass rate.")
    parser.add_argument("--report-dir", type=Path, default=PROJECT_ROOT / "data" / "evals")
    parser.add_argument("--only", default=None, help="Run only the case with this id.")
    args = parser.parse_args(argv)

    if args.target == "live" and args.cases is None:
        parser.error("--target live needs --cases: expected answers are specific to real projects")
    cases = load_cases(args.cases or DEFAULT_CASES)
    if args.only:
        cases = [case for case in cases if case.id == args.only]
    if not cases:
        parser.error("no cases to run")

    settings = get_settings()

    async def run() -> dict[str, Any]:
        credentials = await _live_credentials(settings) if args.target == "live" else None
        return await run_evals(cases, settings=settings, target=args.target, credentials=credentials)

    report = asyncio.run(run())
    args.report_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    json_path = args.report_dir / f"{args.target}-{stamp}.json"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    json_path.with_suffix(".md").write_text(to_markdown(report), encoding="utf-8")

    print(f"\n{report['passed']} of {report['cases']} cases passed ({report['pass_rate'] * 100:.1f}%) "
          f"with {report['model']} on {report['target']} data.")
    for result in report["results"]:
        if not result["passed"]:
            reasons = "; ".join(f"{c['check']}: {c['detail']}" for c in result["checks"] if not c["passed"])
            print(f"  FAILED {result['id']}: {reasons}")
    print(f"Report: {json_path.with_suffix('.md')}")
    return 0 if report["pass_rate"] >= args.min_pass else 1


if __name__ == "__main__":
    sys.exit(main())
