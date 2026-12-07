from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.messages import ToolMessage

from procure_assistant.gateway import GatewayClient
from procure_assistant.knowledge.index import Document, KnowledgeIndex, fts_query
from procure_assistant.knowledge.sync import KnowledgeSync, ServiceTokenProvider, fingerprint
from procure_assistant.tools.base import ToolContext, assert_read_only_path
from procure_assistant.tools.knowledge import FindProjectsArgs, SearchKnowledgeArgs, make_knowledge_tools
from conftest import FakeModels, auth, make_client, parse_sse, text_chunk, tool_chunk
from test_chat import chat, running

PAGE = {"totalPages": 1, "number": 0, "last": True}


def project_row(pid, name, stage, location="Pune", gsv=1000.0, currency="INR"):
    return {"id": pid, "name": name, "stage": stage, "status": "CREATED", "location": location,
            "currencyCode": currency, "projectGSV": gsv, "carpetArea": 100}


@pytest.fixture
def portfolio(platform):
    rows = [project_row("p1", "Orion Tower", "PR", gsv=5_000_000.0),
            project_row("p2", "Vega Campus", "ESTIMATION", "Mumbai", 2_000_000.0),
            project_row("p3", "Lyra Hub", "COMPLETED", "Singapore", 900_000.0, "SGD")]
    platform.rows = rows
    platform.routes.update({
        "/api/procurement/project/list": lambda r: {"content": list(platform.rows), **PAGE, "totalElements": len(platform.rows)},
        "/api/procurement/project/project-with-details/p1": {"id": "p1", "projectDetails": {"totalHeadCount": 380}},
        "/api/procurement/boq/get-by-project/p1/summary": {"id": "b1", "status": "Created", "revisionNumber": 2, "subCategoryIds": []},
        "/api/procurement/boq/item-aggregates/p1": [{"totalAmount": 700000.0, "remainingAmount": 100000.0, "cogsAmount": 560000.0}],
        "/api/procurement/package/list/p1": {"content": [{"id": "k9", "name": "Joinery", "status": "CREATED", "total": 90000}], **PAGE},
        "/api/procurement/package/get-pr/p1": {"content": [
            {"id": "k1", "name": "Flooring PR", "status": "PR", "total": 500000, "sapPONumber": "4500001",
             "vendor": {"name": "Acme Floors"}}], **PAGE},
        "/api/procurement/boq/get-by-project/p3/summary": {},
        "/api/procurement/package/list/p3": {"content": [], **PAGE},
        "/api/procurement/package/get-pr/p3": {"content": [], **PAGE},
    })
    return platform


def kb_settings(settings, **extra):
    return settings.model_copy(update={"kb_enabled": True, "platform_client_id": "svc-client",
                                       "platform_client_secret": "svc-secret", "kb_request_delay_ms": 0, **extra})


async def make_sync(settings, platform):
    from pydantic import SecretStr
    s = kb_settings(settings)
    s = s.model_copy(update={"platform_client_secret": SecretStr("svc-secret")})
    gateway = GatewayClient(s, transport=httpx.MockTransport(platform.handler))
    index = KnowledgeIndex(s.database_path)
    await index.open()
    return s, gateway, index, KnowledgeSync(s, gateway, index)


async def test_sync_indexes_projects_with_a_machine_client_and_only_reads(settings, portfolio):
    s, gateway, index, sync = await make_sync(settings, portfolio)
    summary = await sync.run_cycle()
    assert summary["status"] == "ok" and summary["listed"] == 3 and summary["added"] == 3
    assert summary["refreshed"] == 3 and summary["failed"] == 0

    data_calls = [r for r in portfolio.requests if r.url.path != "/api/authentication/client/token"]
    assert all(r.method == "GET" for r in data_calls)
    assert all(r.headers["authorization"] == "Bearer svc-token-1" for r in data_calls)
    assert all("cookie" not in r.headers for r in data_calls)
    for request in data_calls:
        assert_read_only_path(request.url.path)  # the indexer is bound by the same allow-list
    assert not any("/estimation/" in r.url.path or "/event/" in r.url.path for r in data_calls), \
        "role-scoped records must never be indexed"
    # An ESTIMATION-stage project has no BOQ yet: no BOQ or package calls are made for it.
    assert not any("/p2" in r.url.path and ("/boq/" in r.url.path or "/package/" in r.url.path) for r in data_calls)

    status = await index.status()
    assert status["projects_indexed"] == 3
    assert status["documents"] == {"project": 3, "boq": 1, "package": 1, "pr": 1}
    await index.close()


async def test_service_token_is_cached_and_refreshed_on_expiry(settings, portfolio):
    from pydantic import SecretStr
    s = kb_settings(settings).model_copy(update={"platform_client_secret": SecretStr("svc-secret")})
    gateway = GatewayClient(s, transport=httpx.MockTransport(portfolio.handler))
    now = [0.0]
    tokens = ServiceTokenProvider(s, gateway, clock=lambda: now[0])
    first = await tokens.credentials(); await tokens.credentials()
    assert portfolio.token_requests == 1 and first.bearer_token == "svc-token-1"
    now[0] = 541.0  # 600 s lifetime, refreshed 60 s early
    await tokens.credentials()
    assert portfolio.token_requests == 2

    bad = ServiceTokenProvider(s.model_copy(update={"platform_client_secret": SecretStr("wrong")}), gateway)
    index = KnowledgeIndex(":memory:"); await index.open()
    result = await KnowledgeSync(s, gateway, index, tokens=bad).run_cycle()
    assert result == {"status": "auth_failed"}
    assert (await index.status())["last_cycle_status"] == "auth_failed"
    await index.close()


async def test_changes_in_platform_reach_the_index_on_a_later_cycle(settings, portfolio):
    s, gateway, index, sync = await make_sync(settings, portfolio)
    await sync.run_cycle()
    scopes = ("shared", "procurement")
    assert [r["facts"]["status"] for r in await index.search("Flooring", scopes=scopes, kind="pr")] == ["PR"]

    # Nothing changed and nothing is overdue: the next cycle re-reads no project.
    before = len(portfolio.requests)
    quiet = await sync.run_cycle()
    assert quiet["refreshed"] == 0 and quiet["documents_written"] == 0
    assert len(portfolio.requests) - before == 1, "only the project listing is read"

    # 1. A change visible in the project listing is picked up on the next cycle.
    portfolio.rows[1] = project_row("p2", "Vega Campus", "BOQ", "Mumbai", 2_500_000.0)
    portfolio.routes.update({"/api/procurement/boq/get-by-project/p2/summary": {},
                             "/api/procurement/package/list/p2": {"content": [], **PAGE},
                             "/api/procurement/package/get-pr/p2": {"content": [], **PAGE}})
    changed = await sync.run_cycle()
    assert changed["changed"] == 1 and changed["refreshed"] == 1
    card = (await index.search("Vega", scopes=scopes, kind="project"))[0]
    assert card["facts"]["stage"] == "BOQ" and card["facts"]["projectGSV"] == 2_500_000.0

    # 2. A change NOT visible in the listing (a PR closing) is picked up once the project
    #    is flagged by user activity, or falls due by age.
    portfolio.routes["/api/procurement/package/get-pr/p1"] = {"content": [
        {"id": "k1", "name": "Flooring PR", "status": "CLOSED", "total": 500000, "sapPONumber": "4500001"}], **PAGE}
    assert (await sync.run_cycle())["refreshed"] == 0
    await index.mark_dirty("p1")
    flagged = await sync.run_cycle()
    assert flagged["refreshed"] == 1 and flagged["documents_written"] == 1, "only the changed document is rewritten"
    assert (await index.search("Flooring", scopes=scopes, kind="pr"))[0]["facts"]["status"] == "CLOSED"

    # 3. A project the platform no longer lists (archived) disappears with all its documents.
    portfolio.rows.pop(0)
    removed = await sync.run_cycle()
    assert removed["removed"] == 1
    assert await index.search("Flooring", scopes=scopes) == []
    assert (await index.status())["documents"] == {"project": 2}
    await index.close()


async def test_refresh_is_bounded_per_cycle_and_prioritises_active_projects(settings, portfolio):
    s, gateway, index, _ = await make_sync(settings, portfolio)
    await index.reconcile_projects({
        "a": {"name": "A", "stage": "PR", "fingerprint": "1"},
        "b": {"name": "B", "stage": "COMPLETED", "fingerprint": "1"},
        "c": {"name": "C", "stage": "BOQ", "fingerprint": "1"}})
    args = dict(active_stages=["PR", "BOQ"], active_seconds=1800, idle_seconds=86400)
    assert len(await index.due_projects(limit=2, **args)) == 2, "never-synced projects are due, up to the cap"
    for pid in "abc":
        await index.replace_project_documents(pid, [])
    assert await index.due_projects(limit=10, **args) == []
    import time
    later = time.time() + 3600  # one hour on: active projects are overdue, the completed one is not
    assert sorted(await index.due_projects(limit=10, now=later, **args)) == ["a", "c"]
    await index.mark_dirty("b")
    assert (await index.due_projects(limit=1, now=later, **args)) == ["b"], "a flagged project goes first"
    await index.close()


async def test_one_failing_project_does_not_stop_the_cycle(settings, portfolio):
    portfolio.routes["/api/procurement/package/list/p1"] = httpx.Response(200, content=b"x" * 9_000_000)
    s, gateway, index, sync = await make_sync(settings, portfolio)
    summary = await sync.run_cycle()
    # An oversized package list is skipped for that project; everything else is still indexed.
    assert summary["status"] == "ok" and summary["refreshed"] == 3
    assert (await index.status())["documents"]["project"] == 3
    await index.close()


# ── Search and scope ─────────────────────────────────────────────────────────

def test_free_text_becomes_a_safe_search_expression():
    assert fts_query('acme "floors" OR 1=1; DROP') == '"acme"* AND "floors"* AND "or"* AND "1"* AND "drop"*'.replace(' AND "1"*', "")
    assert fts_query("  ") is None and fts_query("a") is None
    assert fts_query("PO 4500001", any_term=True) == '"po"* OR "4500001"*'


async def test_qs_scope_cannot_see_procurement_records(settings, portfolio):
    s, gateway, index, sync = await make_sync(settings, portfolio)
    await sync.run_cycle()
    ctx = ToolContext(gateway, None, s, knowledge=index)
    qs_search, qs_find = make_knowledge_tools(("shared",))
    proc_search, _ = make_knowledge_tools(("shared", "procurement"))

    hidden = await qs_search.handler(ctx, SearchKnowledgeArgs(query="Acme Floors"))
    assert hidden.data == [], "vendor and PR records are outside the QS agent's scope"
    found = await proc_search.handler(ctx, SearchKnowledgeArgs(query="Acme Floors"))
    assert [d["kind"] for d in found.data] == ["pr"] and found.data[0]["facts"]["sapPONumber"] == "4500001"
    assert found.data[0]["as_of"].endswith("UTC") and "not a live read" in found.computed["note"]

    portfolio_view = await qs_find.handler(ctx, FindProjectsArgs())
    assert portfolio_view.computed["projects_matching"] == 3
    assert portfolio_view.computed["total_gsv_by_currency"] == {"INR": 7_000_000.0, "SGD": 900_000.0}, \
        "amounts in different currencies are never added together"
    assert portfolio_view.computed["by_stage"] == {"COMPLETED": 1, "ESTIMATION": 1, "PR": 1}
    pune = await qs_find.handler(ctx, FindProjectsArgs(location="pun", min_gsv=1_000_000))
    assert [p["name"] for p in pune.data] == ["Orion Tower"]
    await index.close()


async def test_documents_only_rewrite_when_content_changes():
    index = KnowledgeIndex(":memory:"); await index.open()
    await index.reconcile_projects({"p": {"name": "P", "stage": "BOQ", "fingerprint": "1"}})
    doc = Document("project:p", "p", "project", "shared", "P", "Project P.", {"stage": "BOQ"})
    assert (await index.replace_project_documents("p", [doc]))["written"] == 1
    assert (await index.replace_project_documents("p", [doc])) == {"written": 0, "removed": 0, "unchanged": 1}
    assert (await index.replace_project_documents("p", []))["removed"] == 1
    assert await index.search("Project", scopes=("shared",)) == []
    await index.close()


# ── In the chat ──────────────────────────────────────────────────────────────

async def test_agents_report_when_knowledge_sync_is_off(settings, platform):
    def script(role, messages, tools, tool_results):
        if not tool_results:
            return [tool_chunk(("find_projects", {"stage": "BOQ"}))]
        return [text_chunk("Cross-project search is not enabled.")]
    models = FakeModels(script)
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "qs-session", message="How many projects are in BOQ?")
        config = (await http.get("/assistant/config", **auth("qs-session"))).json()
    result = [m for m in models.stream_calls[-1]["messages"] if isinstance(m, ToolMessage)][0]
    assert "knowledge sync is not enabled" in json.loads(result.content)["error"]
    assert config["knowledge"] == {"enabled": False}
    assert events[-1]["meta"]["status"] == "ok"


async def test_chat_uses_the_index_and_flags_the_project_a_user_touches(settings, portfolio):
    index = KnowledgeIndex(":memory:")
    s = settings
    gateway = GatewayClient(s, transport=httpx.MockTransport(portfolio.handler))
    from procure_assistant.api import Services, create_app
    from procure_assistant.store import Store

    def script(role, messages, tools, tool_results):
        if len(tool_results) == 0:
            return [tool_chunk(("find_projects", {"stage": "PR"}))]
        if len(tool_results) == 1:
            return [tool_chunk(("get_project", {"project_id": "p1"}))]
        return [text_chunk("One project is in PR stage.")]

    models = FakeModels(script)
    services = Services(s, gateway=gateway, models=models, store=Store(":memory:"), knowledge=index)
    app = create_app(s, services)
    async with app.router.lifespan_context(app):
        await index.reconcile_projects({"p1": {"name": "Orion Tower", "stage": "PR", "fingerprint": "f"}})
        await index.replace_project_documents("p1", [Document(
            "project:p1", "p1", "project", "shared", "Orion Tower", "Project Orion Tower.",
            {"name": "Orion Tower", "stage": "PR", "projectGSV": 5.0, "currencyCode": "INR"})])
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as http:
            response, events = await chat(http, "qs-session", message="Which projects are in PR stage?")
            config = (await http.get("/assistant/config", **auth("qs-session"))).json()
        first = [m for m in models.stream_calls[-1]["messages"] if isinstance(m, ToolMessage)][0]
        assert json.loads(first.content)["computed"]["projects_matching"] == 1
        assert config["knowledge"]["enabled"] is True and config["knowledge"]["projects_indexed"] == 1
        assert config["knowledge"]["syncing"] is False, "no machine client configured: index is read-only"
        async with index.db.execute("SELECT dirty FROM kb_projects WHERE project_id = 'p1'") as cursor:
            assert (await cursor.fetchone())["dirty"] == 1, "a live lookup flags the project for early refresh"


def test_fingerprint_tracks_listing_changes():
    a = project_row("p", "X", "BOQ")
    assert fingerprint(a) == fingerprint(dict(a))
    assert fingerprint(a) != fingerprint({**a, "stage": "PR"})
    assert fingerprint(a) != fingerprint({**a, "projectGSV": 1.5})
