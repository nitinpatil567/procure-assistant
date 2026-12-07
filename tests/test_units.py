from __future__ import annotations

import httpx
import pytest
from pydantic import ValidationError

from procure_assistant.config import Settings
from procure_assistant.gateway import (
    Forbidden, GatewayClient, GatewayError, SessionCredentials, SessionExpired, Unavailable,
    extract_session_cookie,
)
from procure_assistant.auth import parse_permissions
from procure_assistant.limits import LimitExceeded, RateLimiter, TurnBudget
from procure_assistant.llm import GenerationParams
from procure_assistant.store import make_title
from procure_assistant.tools.base import (
    PathNotAllowed, ToolContext, ToolOutput, assert_read_only_path, render_result,
)
from procure_assistant.tools.procurement import PackageArgs
from procure_assistant.tools.common import SearchProjectsArgs

CREDS = SessionCredentials("PLATFORMSESSION=abc", "csrf")


def client(settings, handler) -> GatewayClient:
    return GatewayClient(settings, transport=httpx.MockTransport(handler))


# ── Read-only enforcement ────────────────────────────────────────────────────

@pytest.mark.parametrize("path", [
    "/api/procurement/project/head-count/rebuild/p1/r1",                 # a GET that writes
    "/api/procurement/estimation/recalculate/r1",                        # a GET that starts a job
    "/api/procurement/estimation/details/r1",
    "/api/procurement/estimation/estimation-status/r1",
    "/api/procurement/boq/refresh-from-erp/p1",                          # a GET that calls another system
    "/api/procurement/boq/get-procurement-closure/p1",
    "/api/procurement/package/refresh-status/k1",
    "/api/procurement/package/refresh-from-erp/k1",
    "/api/procurement/package/approve-pr/k1",
    "/api/procurement/package/revoke/k1",
    "/api/procurement/estimation/revision/approve/r1",
    "/api/procurement/e-catalog/remove/p1/s1",
    "/api/procurement/project/../package/approve-pr/k1",
    "/api/authentication/user",
])
def test_mutating_or_unverified_paths_are_refused(path):
    with pytest.raises(PathNotAllowed):
        assert_read_only_path(path)


@pytest.mark.parametrize("path", [
    "/api/procurement/project",
    "/api/procurement/boq/get-by-project/65f0c1a2b3c4d5e6f7a8b9c0/summary",
    "/api/procurement/package/get-pr/p1",
    "/api/procurement/event/e1",
    "/api/catalogue/sku/details/SKU-001",
])
def test_verified_paths_are_allowed(path):
    assert_read_only_path(path)


async def test_tool_context_never_calls_platform_for_a_disallowed_path(settings):
    seen = []
    gw = client(settings, lambda r: seen.append(r) or httpx.Response(200, json={}))
    ctx = ToolContext(gw, CREDS, settings)
    with pytest.raises(PathNotAllowed):
        await ctx.get("/api/procurement/package/approve-pr/k1")
    assert seen == []


@pytest.mark.parametrize("bad", ["../x", "a/b", "a b", "", "x" * 65, "a?b=1", "a%2Fb"])
def test_record_ids_cannot_carry_path_syntax(bad):
    with pytest.raises(ValidationError):
        PackageArgs(package_id=bad)


def test_search_query_is_bounded():
    with pytest.raises(ValidationError):
        SearchProjectsArgs(query="x" * 81)
    with pytest.raises(ValidationError):
        SearchProjectsArgs(query="x")
    with pytest.raises(ValidationError):
        SearchProjectsArgs(limit=26)
    assert SearchProjectsArgs().query == "" and SearchProjectsArgs(query="  ").query == ""


async def test_projects_can_be_listed_without_a_name(settings):
    from procure_assistant.tools.common import search_projects
    seen = []
    def handler(request):
        seen.append(dict(request.url.params))
        return httpx.Response(200, json={"content": [{"id": "p9", "name": "Newest"}], "totalElements": 40,
                                         "totalPages": 8, "number": 0, "last": False})
    ctx = ToolContext(client(settings, handler), CREDS, settings)

    recent = await search_projects(ctx, SearchProjectsArgs(limit=5))
    assert seen[0] == {"searchQuery": "", "pageNo": "0", "pageSize": "5", "sort": "DESC", "sortByColumn": "id"}
    assert recent.computed["total_records"] == 40 and recent.computed["more_pages_available"] is True
    assert recent.source == "Projects, most recently created"
    assert recent.project is None, "a listing must not silently select a current project"

    await search_projects(ctx, SearchProjectsArgs(limit=5, sort_by="updated"))
    assert seen[1]["sortByColumn"] == "updatedAt"

    named = await search_projects(ctx, SearchProjectsArgs(query="Newest"))
    assert seen[2]["searchQuery"] == "Newest" and named.project == {"id": "p9", "name": "Newest"}


# ── Gateway client ───────────────────────────────────────────────────────────

async def test_gateway_forwards_only_session_and_csrf(settings):
    seen = {}
    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, json={"ok": True})
    assert await client(settings, handler).get_json("/x", CREDS) == {"ok": True}
    assert seen["cookie"] == "PLATFORMSESSION=abc"
    assert seen["x-csrf-token"] == "csrf"
    assert "authorization" not in seen and "userid" not in seen


def test_only_the_session_cookie_is_extracted():
    cookies = {"other": "1", "PLATFORMSESSION": "abc", "_ga": "x"}
    assert extract_session_cookie(cookies, ["__Host-PLATFORMSESSION", "PLATFORMSESSION"]) == "PLATFORMSESSION=abc"
    assert extract_session_cookie({"other": "1"}, ["PLATFORMSESSION"]) == ""


@pytest.mark.parametrize("status,body,expected", [
    (401, b"", SessionExpired),
    (403, b'{"message":"Session check failed; reload the page"}', SessionExpired),
    (403, b"You do not have access to this estimation", Forbidden),
    (500, b"{}", GatewayError),
])
async def test_gateway_error_mapping(settings, status, body, expected):
    gw = client(settings, lambda r: httpx.Response(status, content=body))
    with pytest.raises(expected):
        await gw.get_json("/x", CREDS)


async def test_gateway_retries_transient_failures_then_succeeds(settings):
    calls = []
    def handler(request):
        calls.append(1)
        return httpx.Response(503) if len(calls) == 1 else httpx.Response(200, json=[1])
    assert await client(settings, handler).get_json("/x", CREDS) == [1]
    assert len(calls) == 2


async def test_gateway_gives_up_after_bounded_retries(settings):
    calls = []
    gw = client(settings, lambda r: calls.append(1) or httpx.Response(503))
    with pytest.raises(Unavailable):
        await gw.get_json("/x", CREDS)
    assert len(calls) == settings.gateway_max_retries + 1


async def test_gateway_handles_plain_text_and_empty_bodies(settings):
    assert await client(settings, lambda r: httpx.Response(200, text="no data")).get_json("/x", CREDS) == "no data"
    assert await client(settings, lambda r: httpx.Response(204)).get_json("/x", CREDS) is None


async def test_gateway_caps_response_size(settings):
    small = settings.model_copy(update={"gateway_max_response_bytes": 100_000})
    gw = client(small, lambda r: httpx.Response(200, content=b"x" * 200_000))
    with pytest.raises(GatewayError) as error:
        await gw.get_json("/x", CREDS)
    assert error.value.status == 413


async def test_gateway_requires_a_session(settings):
    with pytest.raises(SessionExpired):
        await client(settings, lambda r: httpx.Response(200)).get_json("/x", SessionCredentials(""))


# ── Shaping, params, limits ──────────────────────────────────────────────────

def test_tool_results_are_truncated_and_say_so(settings):
    rows = [{"id": i, "name": f"row {i}", "empty": None, "_class": "x"} for i in range(500)]
    text = render_result(ToolOutput(data=rows, source="Rows", computed={"rows": 500}), settings)
    assert len(text) <= settings.max_tool_result_chars
    assert '"total":500' in text and "truncated" in text and '"rows":500' in text
    assert "_class" not in text and "empty" not in text


def test_generation_params_are_clamped_to_configured_bounds(settings):
    params = GenerationParams.resolve(settings, temperature=1.9, top_p=0.0001, max_output_tokens=99_999)
    assert params.temperature == settings.max_temperature
    assert params.top_p == 0.05
    assert params.max_output_tokens == settings.max_max_output_tokens
    defaults = GenerationParams.resolve(settings)
    assert (defaults.temperature, defaults.max_output_tokens) == (0.1, 1200)


def test_incoherent_configuration_is_rejected():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, default_temperature=1.5, max_temperature=1.0)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, gateway_url="ftp://x")


def test_rate_limiter_window_and_concurrency(settings):
    now = [0.0]
    limiter = RateLimiter(settings.model_copy(update={"rate_limit_per_minute": 2,
                                                      "max_concurrent_turns_per_user": 1}),
                          clock=lambda: now[0])
    limiter.acquire("u")
    with pytest.raises(LimitExceeded):  # still running
        limiter.acquire("u")
    limiter.release("u")
    limiter.acquire("u"); limiter.release("u")
    with pytest.raises(LimitExceeded) as error:  # third in the same minute
        limiter.acquire("u")
    assert error.value.retry_after and error.value.retry_after <= 61
    limiter.acquire("other"); limiter.release("other")  # users are independent
    now[0] = 61.0
    limiter.acquire("u")


def test_turn_budget_caps_tool_calls():
    budget = TurnBudget(max_tool_calls=2)
    assert budget.take_tool_call() and budget.take_tool_call()
    assert not budget.take_tool_call()
    budget.add_llm_usage("m", 10, 5)
    assert budget.total_tokens == 15


def test_permission_parsing_and_titles():
    assert parse_permissions([{"authority": "qs-head"}, "md", 5, {"x": 1}]) == {"qs-head", "md"}
    assert parse_permissions(None) == frozenset()
    assert make_title("  What   is the total? ") == "What is the total?"
    assert len(make_title("word " * 60)) <= 61


# ── Literal platform routes must never be reachable through an id position ─────────

WRITING_GET_ROUTES = [
    "/api/procurement/package/recalculate-prices",
    "/api/procurement/event/expire-events",
    "/api/procurement/event/rebuild-revisions",
    "/api/procurement/event/backfill-members",
    "/api/procurement/package/abc1\n",
]


@pytest.mark.parametrize("path", WRITING_GET_ROUTES)
def test_literal_route_words_are_not_ids(path):
    from procure_assistant.tools.base import PathNotAllowed, assert_read_only_path, is_record_id

    with pytest.raises(PathNotAllowed):
        assert_read_only_path(path)
    assert not is_record_id(path.rsplit("/", 1)[-1])


@pytest.mark.parametrize("word", ["recalculate-prices", "expire-events", "list", "get-pr"])
def test_tool_arguments_reject_route_words_as_ids(word):
    from pydantic import ValidationError
    from procure_assistant.tools.procurement import EventArgs, PackageArgs

    with pytest.raises(ValidationError):
        PackageArgs(package_id=word)
    with pytest.raises(ValidationError):
        EventArgs(event_id=word)
    assert PackageArgs(package_id="64a7f0c2e4b0a1b2c3d4e5f6").package_id


# ── Room-wise headcount (read-only platform endpoint) ─────────────────────────────

def test_only_the_read_only_room_headcount_route_is_allowed():
    from procure_assistant.tools.base import PathNotAllowed, assert_read_only_path

    base = "/api/procurement/project/head-count"
    assert_read_only_path(f"{base}/room-count-details/read-only/64a7f0c2e4b0a1b2c3d4e5f6/64a7f0c2e4b0a1b2c3d4e5f7")
    for writing in (f"{base}/room-count-details/all/p1/r2",          # a variant that writes on read
                    f"{base}/room-count-details/all/user/p1/r2",
                    f"{base}/sync/p1/r2",                             # starts a job
                    f"{base}/room-count-details/read-only/p1"):
        with pytest.raises(PathNotAllowed):
            assert_read_only_path(writing)


async def test_room_headcount_is_grouped_by_floor_and_category_in_code():
    from procure_assistant.tools.base import ToolContext
    from procure_assistant.tools.qs import ProjectRevisionArgs, get_room_headcount

    class Gateway:
        def __init__(self, payload): self.payload, self.paths = payload, []
        async def get_json(self, path, creds, params=None):
            self.paths.append(path)
            return self.payload

    gateway = Gateway([
        {"id": "a1", "itemCategoryId": "cabins", "details": [
            {"roomType": "Manager cabin", "roomCount": 4, "quantity": 4},
            {"roomType": "Director cabin", "roomCount": 2, "quantity": 2}]},
        {"id": "a2", "itemCategoryId": "floor2__cabins", "details": [
            {"roomType": "Manager cabin", "roomCount": 3, "quantity": 3}]},
        {"id": "a3", "itemCategoryId": "floor2__individual_workpoints", "details": [
            {"roomType": "Workstation", "roomCount": 1, "quantity": 120, "spaceDetails": {"x": 1}}]},
        {"id": "a4", "itemCategoryId": "meeting_rooms", "details": None},
    ])
    out = await get_room_headcount(ToolContext(gateway=gateway, creds=None, settings=None),
                                   ProjectRevisionArgs(project_id="p1", revision_id="r2"))
    assert gateway.paths == ["/api/procurement/project/head-count/room-count-details/read-only/p1/r2"]
    assert [(r["floor"], r["category"], r["roomType"]) for r in out.data] == [
        (1, "cabins", "Director cabin"), (1, "cabins", "Manager cabin"),
        (2, "cabins", "Manager cabin"), (2, "individual_workpoints", "Workstation")]
    assert "spaceDetails" not in out.data[3] and "id" not in out.data[0]
    assert out.computed["total_room_count"] == 10 and out.computed["total_quantity"] == 129
    assert out.computed["by_floor"] == [{"floor": 1, "roomCount": 6, "quantity": 6},
                                        {"floor": 2, "roomCount": 4, "quantity": 123}]
    assert {"category": "cabins", "roomCount": 9, "quantity": 9} in out.computed["by_category_all_floors"]
    # one floor's categories are computed too, so the model never sums a truncated row list
    assert out.computed["by_floor_and_category"] == [
        {"floor": 1, "category": "cabins", "roomCount": 6, "quantity": 6},
        {"floor": 2, "category": "cabins", "roomCount": 3, "quantity": 3},
        {"floor": 2, "category": "individual_workpoints", "roomCount": 1, "quantity": 120}]

    empty = await get_room_headcount(ToolContext(gateway=Gateway(None), creds=None, settings=None),
                                     ProjectRevisionArgs(project_id="p1", revision_id="r2"))
    assert empty.data == [] and "No room counts" in empty.computed["note"]
