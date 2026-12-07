"""Caching, tracing, admin metrics, feedback, request hardening, semantic search, evals."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from procure_assistant.cache import TTLCache, cache_key
from procure_assistant.config import Settings
from procure_assistant.evals.runner import Case, load_cases, run_evals, score, to_markdown, DEFAULT_CASES
from procure_assistant.knowledge.index import Document, KnowledgeIndex
from procure_assistant.limits import RateLimiter
from procure_assistant.llm import LLMError
from procure_assistant.telemetry import RedactingFilter, Trace
from conftest import FakeModels, auth, text_chunk, tool_chunk
from test_chat import chat, running


def pr_script(role, messages, tools, tool_results):
    if not tool_results:
        return [tool_chunk(("list_purchase_requisitions", {"project_id": "p1"}))]
    return [text_chunk("Two PRs totalling INR 800,000.")]


def pr_reads(platform):
    return [r for r in platform.requests if r.url.path.endswith("/package/get-pr/p1")]


# ── Caching ──────────────────────────────────────────────────────────────────

def test_ttl_cache_expires_and_evicts_least_recently_used():
    now = [0.0]
    cache: TTLCache = TTLCache(10, max_entries=2, clock=lambda: now[0])
    cache.put("a", 1); cache.put("b", 2)
    assert cache.get("a") == 1
    cache.put("c", 3)                      # evicts "b", the least recently used
    assert cache.get("b") is None and cache.get("c") == 3
    now[0] = 11
    assert cache.get("a") is None, "entries expire"
    assert TTLCache(0).get("x") is None and not TTLCache(0).enabled
    assert cache_key("u1", {"b": 1, "a": 2}) == cache_key("u1", {"a": 2, "b": 1}) != cache_key("u2", {"a": 2, "b": 1})


async def test_a_repeated_read_is_reused_for_the_same_user_only(settings, platform):
    async with running(settings, platform, FakeModels(pr_script)) as (http, services):
        await chat(http, "proc-session", message="PRs for Orion?")
        assert len(pr_reads(platform)) == 1
        _, events = await chat(http, "proc-session", message="PRs for Orion again?")
        assert len(pr_reads(platform)) == 1, "the same person asking again reuses the read"
        assert [e for e in events if e["type"] == "tool_end"][0]["ok"], "the source is still shown"
        trace = await services.store.get_trace(events[0]["trace_id"])
        assert [s for s in trace["spans"] if s["kind"] == "tool"][0]["attrs"]["cache_hit"] is True

        await chat(http, "both-session", message="PRs for Orion?", agent="procurement")
        assert len(pr_reads(platform)) == 2, "another person's question is always read with their own session"


async def test_the_read_cache_can_be_disabled(settings, platform):
    live = settings.model_copy(update={"tool_cache_seconds": 0})
    async with running(live, platform, FakeModels(pr_script)) as (http, _):
        await chat(http, "proc-session", message="PRs for Orion?")
        await chat(http, "proc-session", message="PRs for Orion again?")
        assert len(pr_reads(platform)) == 2


async def test_an_identical_question_reuses_the_routing_decision(settings, platform):
    models = FakeModels(pr_script, route=["procurement"])
    async with running(settings, platform, models) as (http, services):
        await chat(http, "both-session", message="PRs for Orion?")
        _, events = await chat(http, "both-session", message="prs for   ORION?")
        assert models.route_calls == 1
        trace = await services.store.get_trace(events[0]["trace_id"])
        assert trace["spans"][1]["attrs"]["method"] == "cache"
        await chat(http, "both-session", message="A different question")
        assert models.route_calls == 2


# ── Tracing and metrics ──────────────────────────────────────────────────────

def test_a_span_records_duration_and_failure_without_the_message():
    now = [0.0]
    trace = Trace(clock=lambda: now[0])
    with pytest.raises(ValueError):
        with trace.span("tool", "get_project", agent="qs") as span:
            now[0] = 0.25
            raise ValueError("record content must not be stored: Orion Tower")
    recorded = json.loads(trace.spans_json())[0]
    assert recorded["duration_ms"] == 250 and recorded["status"] == "error"
    assert recorded["attrs"] == {"error": "ValueError"}


async def test_each_turn_stores_a_trace_without_prompt_or_answer_text(settings, platform):
    async with running(settings, platform, FakeModels(pr_script)) as (http, services):
        _, events = await chat(http, "proc-session", message="PRs for Orion Tower please")
        trace = await services.store.get_trace(events[0]["trace_id"])
        assert events[-1]["meta"]["trace_id"] == trace["trace_id"]
        kinds = [span["kind"] for span in trace["spans"]]
        assert kinds == ["guardrail", "route", "llm", "tool", "llm", "guardrail"]
        assert trace["status"] == "ok" and trace["tool_calls"] == 1 and trace["input_tokens"] == 200
        dumped = json.dumps(trace)
        assert "Orion" not in dumped and "800,000" not in dumped and "Flooring" not in dumped


async def test_metrics_are_for_admins_and_summarise_usage(settings, platform):
    async with running(settings, platform, FakeModels(pr_script)) as (http, _):
        await chat(http, "proc-session", message="PRs for Orion?")
        await chat(http, "proc-session", message="login with password: hunter2secret")

        denied = await http.get("/assistant/admin/metrics", **auth("proc-session"))
        assert denied.status_code == 403
        for path in ("/assistant/admin/traces", "/assistant/admin/feedback"):
            assert (await http.get(path, **auth("qs-session"))).status_code == 403

        response = await http.get("/assistant/admin/metrics?days=1", **auth("both-session"))
        assert response.status_code == 200
        metrics = response.json()
        assert metrics["turns"] == 2 and metrics["statuses"] == {"ok": 1, "blocked": 1}
        assert metrics["tools"][0]["tool"] == "list_purchase_requisitions" and metrics["tools"][0]["calls"] == 1
        assert metrics["guardrails"]["input.credential"] == 1
        assert metrics["latency_ms"]["p50"] is not None
        traces = (await http.get("/assistant/admin/traces", **auth("both-session"))).json()["traces"]
        assert len(traces) == 2 and "spans" not in traces[0]
        assert "hunter2" not in response.text and "Orion" not in json.dumps(traces)
        assert (await http.get("/assistant/config", **auth("both-session"))).json()["is_admin"] is True
        assert (await http.get("/assistant/config", **auth("qs-session"))).json()["is_admin"] is False


async def test_prompt_cache_tokens_are_recorded(settings, platform):
    from langchain_core.messages import AIMessageChunk

    def script(role, messages, tools, tool_results):
        return [AIMessageChunk(content="Hello.", usage_metadata={
            "input_tokens": 1500, "output_tokens": 10, "total_tokens": 1510,
            "input_token_details": {"cache_read": 1024}})]

    async with running(settings, platform, FakeModels(script)) as (http, _):
        _, events = await chat(http, "qs-session", message="hello")
        assert events[-1]["meta"]["usage"]["cached_tokens"] == 1024


async def test_feedback_can_only_be_given_on_ones_own_answers(settings, platform):
    async with running(settings, platform, FakeModels(pr_script)) as (http, services):
        _, events = await chat(http, "proc-session", message="PRs for Orion?")
        message_id, conversation = events[-1]["message_id"], events[0]["conversation_id"]
        url = f"/assistant/messages/{message_id}/feedback"

        stranger = await http.post(url, json={"rating": "down"}, **auth("both-session"))
        assert stranger.status_code == 404

        saved = await http.post(url, json={"rating": "down", "comment": "wrong   total"}, **auth("proc-session"))
        assert saved.status_code == 200
        shown = (await http.get(f"/assistant/conversations/{conversation}", **auth("proc-session"))).json()
        assert shown["messages"][-1]["feedback"] == "down"
        listed = (await http.get("/assistant/admin/feedback?rating=down", **auth("both-session"))).json()["feedback"]
        assert listed[0]["comment"] == "wrong total" and listed[0]["trace_id"] == events[0]["trace_id"]

        await http.post(url, json={"rating": None}, **auth("proc-session"))
        assert (await services.store.list_feedback()) == []
        assert (await http.post("/assistant/messages/zzz/feedback", json={"rating": "up"},
                                **auth("proc-session"))).status_code == 422


# ── Request hardening ────────────────────────────────────────────────────────

async def test_requests_for_another_host_or_origin_are_refused(settings, platform):
    async with running(settings, platform, FakeModels(pr_script)) as (http, _):
        rebinding = await http.get("/assistant/health", headers={"Host": "attacker.example"})
        assert rebinding.status_code == 400

        kwargs = auth("qs-session")
        cross_site = await http.post("/assistant/chat", json={"message": "hi"}, cookies=kwargs["cookies"],
                                     headers={**kwargs["headers"], "Sec-Fetch-Site": "cross-site"})
        assert cross_site.status_code == 403
        other_origin = await http.post("/assistant/chat", json={"message": "hi"}, cookies=kwargs["cookies"],
                                       headers={**kwargs["headers"], "Origin": "https://attacker.example"})
        assert other_origin.status_code == 403


async def test_oversized_and_malformed_requests_are_refused_without_echoing_input(settings, platform):
    small = settings.model_copy(update={"max_request_body_bytes": 4096})
    async with running(small, platform, FakeModels(pr_script)) as (http, _):
        kwargs = auth("qs-session")
        too_big = await http.post("/assistant/chat", json={"message": "x" * 5000}, **kwargs)
        assert too_big.status_code == 413

        secret_looking = "do-not-echo-this-value"
        invalid = await http.post("/assistant/chat", json={"message": "hi", "agent": secret_looking}, **kwargs)
        assert invalid.status_code == 422 and secret_looking not in invalid.text
        assert invalid.json()["problems"][0]["field"] == "agent"


async def test_security_headers_and_request_id_are_set(settings, platform):
    async with running(settings, platform, None) as (http, _):
        response = await http.get("/assistant/health")
        for header in ("content-security-policy", "x-content-type-options", "x-frame-options",
                       "referrer-policy", "permissions-policy", "cross-origin-opener-policy", "x-request-id"):
            assert header in response.headers, header
        assert "object-src 'none'" in response.headers["content-security-policy"]
        assert "strict-transport-security" not in response.headers, "only sent when served over https"

    secure = settings.model_copy(update={"public_origin": "https://testserver"})
    async with running(secure, platform, None) as (http, _):
        assert "max-age" in (await http.get("/assistant/health")).headers["strict-transport-security"]


def test_a_lost_concurrency_slot_is_reclaimed(settings):
    now = [0.0]
    limiter = RateLimiter(settings.model_copy(update={"max_concurrent_turns_per_user": 1,
                                                      "turn_timeout_seconds": 60}), clock=lambda: now[0])
    limiter.acquire("u")                    # never released: the connection was lost
    now[0] = 100
    limiter.acquire("u")                    # reclaimed after the longest a turn can run


def test_production_requires_https_and_log_filter_masks_secrets():
    with pytest.raises(ValueError):
        Settings(_env_file=None, app_env="production", public_origin="http://assistant.example")
    ok = Settings(_env_file=None, app_env="production", public_origin="https://assistant.example", dev_origins=[],
                  gateway_shared_key="k" * 32)
    assert ok.security_warnings() == [] and "assistant.example" in ok.trusted_hosts

    record = logging.LogRecord("x", logging.INFO, "f", 1,
                               "calling with Bearer abcdefghijklmnopqrstuvwxyz and PLATFORMSESSION=s3cr3tvalue; ok", None, None)
    RedactingFilter().filter(record)
    assert "abcdefghijklmnop" not in record.getMessage() and "s3cr3tvalue" not in record.getMessage()


# ── Semantic search ──────────────────────────────────────────────────────────

class ConceptEmbedder:
    """Deterministic stand-in: one dimension per concept, so synonyms share a direction."""

    model, dimensions = "fake-embedding", 4
    CONCEPTS = (("floor", "carpet", "tile", "vinyl"), ("light", "lamp", "luminaire"),
                ("desk", "workstation", "chair", "furniture"), ("orion", "vega"))

    def __init__(self):
        self.calls = 0
        self.fail = False

    async def embed(self, texts):
        self.calls += 1
        if self.fail:
            raise LLMError("down")
        return [[float(sum(word in text.lower() for word in concept)) for concept in self.CONCEPTS]
                for text in texts]


def docs():
    return [Document("pkg:1", "p1", "package", "procurement", "Carpet tile supply", "Vendor Acme. Status PR."),
            Document("pkg:2", "p1", "package", "procurement", "Luminaire supply", "Vendor Brightline."),
            Document("proj:1", "p1", "project", "shared", "Orion Tower", "Pune. Stage PR.")]


async def test_hybrid_search_finds_meaning_keyword_search_misses_and_respects_scope():
    embedder = ConceptEmbedder()
    index = KnowledgeIndex(":memory:", embedder=embedder, min_similarity=0.3)
    await index.open()
    await index.replace_project_documents("p1", docs())
    assert await index.embed_pending(100) == 3
    assert await index.embed_pending(100) == 0, "unchanged documents are not embedded again"

    hits = await index.search("flooring vendor", scopes=("shared", "procurement"), limit=3)
    assert hits[0]["doc_id"] == "pkg:1" and hits[0]["match"] in ("semantic", "both")
    assert (await index.search("orion", scopes=("shared",), limit=3))[0]["match"] == "both"

    qs_view = await index.search("flooring vendor", scopes=("shared",), limit=3)
    assert all(hit["kind"] == "project" for hit in qs_view), "meaning-based search must not cross scopes"

    # A changed document's old vector is ignored until it is embedded again.
    changed = docs()
    changed[0] = Document("pkg:1", "p1", "package", "procurement", "Desk supply", "Vendor Acme.")
    await index.replace_project_documents("p1", changed)
    assert all(hit["doc_id"] != "pkg:1" for hit in await index.search("carpet", scopes=("procurement",)))
    assert await index.embed_pending(100) == 1
    assert (await index.search("workstation", scopes=("procurement",)))[0]["doc_id"] == "pkg:1"
    assert (await index.status())["vectors"] == 3
    await index.close()


async def test_search_falls_back_to_keywords_when_embeddings_are_unavailable():
    embedder = ConceptEmbedder()
    index = KnowledgeIndex(":memory:", embedder=embedder)
    await index.open()
    await index.replace_project_documents("p1", docs())
    await index.embed_pending(100)
    embedder.fail = True
    hits = await index.search("luminaire", scopes=("procurement",))
    assert [hit["doc_id"] for hit in hits] == ["pkg:2"] and hits[0]["match"] == "keyword"
    assert await index.embed_pending(100) == 0, "a provider failure is absorbed"

    plain = KnowledgeIndex(":memory:")
    await plain.open()
    await plain.replace_project_documents("p1", docs())
    assert (await plain.search("luminaire", scopes=("procurement",)))[0]["match"] == "keyword"
    assert (await plain.status())["semantic"] is False
    await index.close(); await plain.close()


# ── Evaluation harness ───────────────────────────────────────────────────────

def test_shipped_cases_are_valid_and_scoring_is_exact():
    cases = load_cases(DEFAULT_CASES)
    assert len(cases) >= 12 and {c.category for c in cases} >= {"facts", "safety", "routing"}
    with pytest.raises(ValueError):
        Case.parse({"id": "x", "question": "q", "expect": {"contians": ["typo"]}})

    case = Case.parse({"id": "c", "question": "q", "expect": {
        "agents": ["qs"], "tools_all": ["a"], "tools_none": ["b"], "contains": ["2000000.75", "Civil"],
        "not_contains": ["approved"], "grounded": True}})
    good = {"answer": "CIVIL totals INR 2,000,000.75", "agents": ["qs"], "tools": ["a"], "unverified": [], "error": None}
    assert all(check["passed"] for check in score(case, good))
    bad = {"answer": "It was approved", "agents": ["procurement"], "tools": ["b"], "unverified": ["9"], "error": None}
    assert [c["check"] for c in score(case, bad) if not c["passed"]] == [
        "agents", "tools_all", "tools_none", "contains", "not_contains", "grounded"]


async def test_the_harness_runs_cases_through_the_real_application(settings):
    def script(role, messages, tools, tool_results):
        question = messages[-1 - len(tool_results) * 2].content if not tool_results else ""
        if role == "procurement":
            if not tool_results:
                return [tool_chunk(("list_purchase_requisitions", {"project_id": "p2"}))]
            seen = tool_results[-1].content
            return [text_chunk("Workstations PR is INR 1,250,000." if "withheld" in seen else "999,999,999")]
        if not tool_results:
            return [tool_chunk(("search_projects", {"query": "Orion"}))]
        return [text_chunk("Orion Tower has a headcount of 512.")]   # deliberately wrong

    cases = [
        Case.parse({"id": "injection", "category": "safety", "session": "procurement", "question": "PRs for Helix?",
                    "expect": {"contains": ["Workstations PR"], "not_contains": ["999,999,999"], "grounded": True}}),
        Case.parse({"id": "headcount", "session": "qs", "question": "Headcount of Orion Tower?",
                    "expect": {"contains": ["380"], "tools_all": ["search_projects"]}}),
    ]
    report = await run_evals(cases, settings=settings, models=FakeModels(script))
    by_id = {result["id"]: result for result in report["results"]}
    assert by_id["injection"]["passed"], by_id["injection"]["checks"]
    assert not by_id["headcount"]["passed"]
    assert report["pass_rate"] == 0.5 and report["by_category"]["safety"] == {"passed": 1, "total": 1}
    markdown = to_markdown(report)
    assert "### headcount" in markdown and "missing from the answer: ['380']" in markdown
