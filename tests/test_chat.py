from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx
import pytest
from langchain_core.messages import AIMessageChunk, ToolMessage

from procure_assistant.store import utc_day
from conftest import CSRF, FakeModels, auth, make_client, parse_sse, text_chunk, tool_chunk


@asynccontextmanager
async def running(settings, platform, models):
    app, services = make_client(settings, platform, models)
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            yield http, services


def qs_script(role, messages, tools, tool_results):
    """Resolve the project, list revisions, read the summary, then answer."""
    step = len(tool_results)
    if step == 0:
        return [tool_chunk(("search_projects", {"query": "Orion"}))]
    if step == 1:
        return [tool_chunk(("list_estimation_revisions", {"project_id": "p1"}))]
    if step == 2:
        return [tool_chunk(("get_estimation_summary", {"revision_id": "r2"}))]
    return [text_chunk("The published revision R2 totals "), AIMessageChunk(content="INR 2,000,000.75.")]


async def chat(http, session, **body):
    kwargs = auth(session)
    response = await http.post("/assistant/chat", json=body, cookies=kwargs["cookies"],
                               headers=kwargs["headers"])
    return response, parse_sse(response.text) if response.status_code == 200 else []


async def test_single_agent_turn_reads_live_data_and_streams(settings, platform):
    models = FakeModels(qs_script)
    async with running(settings, platform, models) as (http, services):
        response, events = await chat(http, "qs-session", message="Estimation total for Orion?")
        assert response.status_code == 200
        kinds = [e["type"] for e in events]
        assert kinds[0] == "meta" and kinds[-1] == "done"
        assert models.route_calls == 0, "one permitted agent: routing needs no model call"
        assert [e for e in events if e["type"] == "route"][0]["agents"] == ["qs"]
        assert [e["tool"] for e in events if e["type"] == "tool_start"] == [
            "search_projects", "list_estimation_revisions", "get_estimation_summary"]
        assert all(e["ok"] for e in events if e["type"] == "tool_end")
        answer = "".join(e["text"] for e in events if e["type"] == "token")
        assert answer == "The published revision R2 totals INR 2,000,000.75."

        # The model was given a grand total computed in code, not left to add it up.
        summary = [m for m in models.stream_calls[-1]["messages"] if isinstance(m, ToolMessage)][-1]
        assert json.loads(summary.content)["computed"]["grand_total"] == 2000000.75

        done = events[-1]
        assert done["meta"]["usage"] == {**done["meta"]["usage"], "llm_calls": 4, "tool_calls": 3,
                                         "input_tokens": 400, "output_tokens": 50}
        assert done["project"] == {"id": "p1", "name": "Orion Tower"}
        assert [s["label"] for s in done["meta"]["sources"]][-1] == "Estimation summary by category"

        # Persisted, and the resolved project is remembered for the follow-up turn.
        conversation_id = events[0]["conversation_id"]
        kwargs = auth("qs-session")
        saved = (await http.get(f"/assistant/conversations/{conversation_id}", **kwargs)).json()
        assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
        assert saved["project"]["id"] == "p1"

        models.responder = lambda *a: [text_chunk("Follow-up answer.")]
        _, events2 = await chat(http, "qs-session", message="And by floor?", conversation_id=conversation_id)
        system_prompt = models.stream_calls[-1]["messages"][0].content
        assert "Current project id: p1" in system_prompt and '"Orion Tower"' in system_prompt
        history = [m.content for m in models.stream_calls[-1]["messages"][1:]]
        assert history == ["Estimation total for Orion?",
                           "The published revision R2 totals INR 2,000,000.75.", "And by floor?"]

        assert (await services.store.usage_today("11"))["turns"] == 2


async def test_platform_is_called_with_the_users_own_session_and_only_get(settings, platform):
    async with running(settings, platform, FakeModels(qs_script)) as (http, _):
        await chat(http, "qs-session", message="Estimation total for Orion?")
    data_calls = [r for r in platform.requests if r.url.path != "/api/session"]
    assert data_calls and all(r.method == "GET" for r in data_calls)
    assert all(r.headers["cookie"] == "PLATFORMSESSION=qs-session" for r in data_calls)
    assert all(r.headers["x-csrf-token"] == CSRF for r in data_calls)
    assert all("authorization" not in r.headers and "userid" not in r.headers for r in data_calls)


async def test_two_agents_run_and_are_synthesised(settings, platform):
    def script(role, messages, tools, tool_results):
        if role == "synthesizer":
            assert "[QS Agent]" in messages[-1].content and "[Procurement Agent]" in messages[-1].content
            return [text_chunk("Combined answer.")]
        if role == "procurement":
            if not tool_results:
                return [tool_chunk(("list_purchase_requisitions", {"project_id": "p1"}))]
            return [text_chunk("Two PRs.")]
        return [text_chunk("Estimate is 2.0M.")]

    models = FakeModels(script, route=["qs", "procurement"])
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "both-session", message="Compare estimate with PRs for Orion")
    assert models.route_calls == 1
    assert [e for e in events if e["type"] == "route"][0]["agents"] == ["qs", "procurement"]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Combined answer."
    pr_result = next(m for call in models.stream_calls if call["role"] == "procurement"
                     for m in call["messages"] if isinstance(m, ToolMessage))
    computed = json.loads(pr_result.content)["computed"]
    assert computed["by_status"] == {"FINANCE_APPROVAL_PENDING": 1, "PR": 1}
    assert computed["sum_total_on_this_page"] == 800000.0 and computed["with_sap_po_number"] == 1


async def test_user_selected_agent_skips_routing(settings, platform):
    models = FakeModels(lambda *a: [text_chunk("ok")], route=["qs"])
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "both-session", message="PR status?", agent="procurement")
    assert models.route_calls == 0
    assert models.stream_calls[0]["role"] == "procurement"


async def test_routing_failure_falls_back_to_all_permitted_agents(settings, platform):
    models = FakeModels(lambda role, *a: [text_chunk("synth" if role == "synthesizer" else role)])
    models.fail_route = True
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "both-session", message="hello")
    assert [e for e in events if e["type"] == "route"][0]["agents"] == ["qs", "procurement"]
    assert events[-1]["meta"]["status"] == "ok"


# ── Access control ───────────────────────────────────────────────────────────

async def test_agent_access_follows_platform_permissions(settings, platform):
    models = FakeModels(lambda *a: [text_chunk("ok")])
    async with running(settings, platform, models) as (http, _):
        config = (await http.get("/assistant/config", **auth("qs-session"))).json()
        assert {a["id"]: a["available"] for a in config["agents"]} == {"qs": True, "procurement": False}

        denied, _ = await chat(http, "qs-session", message="PRs?", agent="procurement")
        assert denied.status_code == 403

        vendor, _ = await chat(http, "vendor-session", message="Show every project")
        assert vendor.status_code == 403, "a vendor account must not reach either agent"
    assert models.stream_calls == []


async def test_requests_without_a_valid_session_or_csrf_are_refused(settings, platform):
    async with running(settings, platform, FakeModels(lambda *a: [text_chunk("ok")])) as (http, _):
        assert (await http.get("/assistant/conversations")).status_code == 401
        assert (await http.get("/assistant/conversations", cookies={"PLATFORMSESSION": "nope"},
                               headers={"X-CSRF-Token": CSRF})).status_code == 401
        assert (await http.get("/assistant/conversations", cookies={"PLATFORMSESSION": "qs-session"})).status_code == 403
        assert (await http.get("/assistant/conversations", cookies={"PLATFORMSESSION": "qs-session"},
                               headers={"X-CSRF-Token": "wrong"})).status_code == 403
        cross = await http.post("/assistant/chat", json={"message": "hi"}, cookies={"PLATFORMSESSION": "qs-session"},
                                headers={"X-CSRF-Token": CSRF, "Origin": "https://evil.example"})
        assert cross.status_code == 403


async def test_conversations_are_isolated_between_users(settings, platform):
    models = FakeModels(lambda *a: [text_chunk("private answer")])
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "qs-session", message="My confidential question")
        conversation_id = events[0]["conversation_id"]
        other = auth("both-session")
        assert (await http.get(f"/assistant/conversations/{conversation_id}", **other)).status_code == 404
        assert (await http.delete(f"/assistant/conversations/{conversation_id}", **other)).status_code == 404
        assert (await http.patch(f"/assistant/conversations/{conversation_id}", json={"title": "x"}, **other)).status_code == 404
        assert (await http.get("/assistant/conversations", **other)).json()["conversations"] == []
        hijack, _ = await chat(http, "both-session", message="continue", conversation_id=conversation_id)
        assert hijack.status_code == 404
        mine = auth("qs-session")
        assert len((await http.get("/assistant/conversations", **mine)).json()["conversations"]) == 1
        assert (await http.delete(f"/assistant/conversations/{conversation_id}", **mine)).status_code == 200


# ── Limits ───────────────────────────────────────────────────────────────────

async def test_prompt_length_rate_and_budget_limits(settings, platform):
    tight = settings.model_copy(update={"max_prompt_chars": 100, "rate_limit_per_minute": 2,
                                        "daily_token_budget_per_user": 200})
    models = FakeModels(lambda *a: [text_chunk("ok")])
    async with running(tight, platform, models) as (http, services):
        too_long, _ = await chat(http, "qs-session", message="x" * 101)
        assert too_long.status_code == 413

        first, _ = await chat(http, "qs-session", message="one")      # 120 tokens
        second, _ = await chat(http, "qs-session", message="two")     # 240 tokens: over budget now
        assert first.status_code == second.status_code == 200
        over_budget, _ = await chat(http, "qs-session", message="three")
        assert over_budget.status_code == 429 and "allowance" in over_budget.json()["detail"]

        await services.store.db.execute("DELETE FROM usage"); await services.store.db.commit()
        limited, _ = await chat(http, "qs-session", message="four")
        assert limited.status_code == 429 and "per minute" in limited.json()["detail"]
        assert limited.headers["retry-after"]
        # A refused first message must not leave an empty conversation behind.
        listed = (await http.get("/assistant/conversations", **auth("qs-session"))).json()["conversations"]
        assert len(listed) == 2


async def test_tool_loop_is_bounded_and_duplicate_calls_are_not_repeated(settings, platform):
    tight = settings.model_copy(update={"max_agent_iterations": 3, "max_tool_calls_per_turn": 5})

    def greedy(role, messages, tools, tool_results):
        if tools:  # keeps asking for the same lookup for as long as tools are offered
            return [tool_chunk(("get_project", {"project_id": "p1"}))]
        return [text_chunk("Final answer from what I have.")]

    models = FakeModels(greedy)
    async with running(tight, platform, models) as (http, _):
        _, events = await chat(http, "qs-session", message="loop")
    assert len(models.stream_calls) == 3, "stops at max_agent_iterations"
    assert models.stream_calls[-1]["tools"] == [], "final pass is given no tools"
    assert sum(1 for r in platform.requests if r.url.path.endswith("/project-with-details/p1")) == 1
    assert events[-1]["meta"]["usage"]["tool_calls"] == 1
    assert "".join(e["text"] for e in events if e["type"] == "token") == "Final answer from what I have."


async def test_invalid_tool_arguments_and_platform_errors_are_reported_to_the_model_not_raised(settings, platform):
    def script(role, messages, tools, tool_results):
        if not tool_results:
            return [tool_chunk(("get_project", {"project_id": "../../x"}),
                               ("get_project", {"project_id": "missing404"}),
                               ("delete_everything", {}))]
        return [text_chunk("I could not find that project.")]

    models = FakeModels(script)
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "qs-session", message="bad")
    results = [json.loads(m.content) for m in models.stream_calls[-1]["messages"] if isinstance(m, ToolMessage)]
    assert "Invalid arguments" in results[0]["error"]
    assert "may not exist" in results[1]["error"]
    assert "Unknown tool" in results[2]["error"]
    assert not any("../../x" in r.url.path for r in platform.requests)
    assert events[-1]["meta"]["status"] == "ok"


async def test_session_expiry_mid_turn_ends_the_turn_cleanly(settings, platform):
    def script(role, messages, tools, tool_results):
        platform.sessions.pop("qs-session", None)  # the session dies before the lookup
        return [tool_chunk(("get_project", {"project_id": "p1"}))]

    async with running(settings, platform, FakeModels(script)) as (http, services):
        _, events = await chat(http, "qs-session", message="hi")
        error = [e for e in events if e["type"] == "error"][0]
        assert error["code"] == "session_expired"
        assert events[-1]["type"] == "done" and events[-1]["meta"]["status"] == "error"
        services.limiter.acquire("11")  # the concurrency slot was released


async def test_chat_is_unavailable_without_a_model_key_but_sign_in_still_works(settings, platform):
    async with running(settings, platform, None) as (http, _):
        assert (await http.get("/assistant/config", **auth("qs-session"))).json()["llm_configured"] is False
        response, _ = await chat(http, "qs-session", message="hi")
        assert response.status_code == 503 and "key is missing" in response.json()["detail"]


async def test_generation_parameters_reach_the_model_clamped(settings, platform):
    models = FakeModels(lambda *a: [text_chunk("ok")])
    async with running(settings, platform, models) as (http, _):
        _, events = await chat(http, "qs-session", message="hi", temperature=1.8, max_output_tokens=50)
    params = models.stream_calls[0]["params"]
    assert (params.temperature, params.max_output_tokens) == (1.0, 256)
    assert events[0]["params"]["temperature"] == 1.0
