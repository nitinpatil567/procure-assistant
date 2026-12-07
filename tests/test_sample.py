"""The sample dataset and the stand-in platform that serves it.

These tests need no model key: where a chat is run, the model is scripted.
"""

from __future__ import annotations

import httpx
import pytest

from procure_assistant.evals.simulated import COOKIE, CSRF
from procure_assistant.sample.ask import ask_all
from procure_assistant.sample.platform import USERS, SamplePlatform, load_dataset
from procure_assistant.tools.base import READ_ONLY_PATHS
from procure_assistant.tools.common import reset_master_data_cache

from conftest import FakeModels, text_chunk, tool_chunk


def get(platform: SamplePlatform, path: str, session: str = "admin", **params):
    reset_master_data_cache()
    response = platform.handler(httpx.Request(
        "GET", "http://sample" + path, params=params,
        headers={"cookie": f"{COOKIE}={session}-session", "x-csrf-token": CSRF}))
    return response.status_code, response.json()


def test_every_total_in_the_dataset_agrees_with_its_lines():
    data = load_dataset()
    for project in data["projects"]:
        pid, published = project["id"], project["publishedEstimationRevisionId"]
        assert project["projectNSV"] == project["projectGSV"] - project["projectCOGS"]
        summaries = data["estimations"][pid]["summaries"]
        for rid, views in summaries.items():
            by_category = sum(part["total"] for part in views["category"]["parts"])
            by_room = sum(part["total"] for part in views["room"]["parts"])
            by_floor = sum(part["total"] for floor in views["floor"] for part in floor["summary"]["parts"])
            assert by_category == by_room == by_floor, (pid, rid)
            for part in views["category"]["parts"]:
                assert part["total"] == sum(i["totalQuantity"] * i["sellingPrice"] for i in part["items"])
        if published and pid in data["boq"]:
            estimate = sum(part["total"] for part in summaries[published]["category"]["parts"])
            boq = data["boq"][pid]
            assert boq["totalGsv"] == estimate == project["projectGSV"]
            assert sum(row["totalAmount"] for row in boq["aggregates"]) == estimate
        for package in data["packages"].get(pid, []):
            assert package["total"] == sum(item["total"] for item in package["items"])
            assert package["totalCogs"] == sum(item["totalCogs"] for item in package["items"])


def test_the_sample_platform_only_serves_paths_on_the_read_only_allow_list():
    platform = SamplePlatform()
    paths = {
        "/api/procurement/project": {"searchQuery": "meridian"},
        "/api/procurement/project/primary-details/p101": {},
        "/api/procurement/project/parameter/all/p101/r1012": {},
        "/api/procurement/project/head-count/room-count-details/read-only/p101/r1012": {},
        "/api/procurement/estimation/revision/list/p102": {},
        "/api/procurement/estimation/get-summary/r1012": {},
        "/api/procurement/estimation/get-room-summary/r1012": {},
        "/api/procurement/estimation/get-floor-summary/r1012": {},
        "/api/procurement/e-catalog/get-subcategory-item-details/p101/sub102": {"revisionId": "r1012"},
        "/api/procurement/boq/get-by-project/p101/summary": {},
        "/api/procurement/boq/item-aggregates/p101": {},
        "/api/procurement/boq/item-aggregates/p101/sub-category/sub102": {},
        "/api/procurement/boq/get-total-gsv/p101": {},
        "/api/procurement/boq/sync-errors/p101": {},
        "/api/procurement/boq/variation-sap-status/p105": {},
        "/api/procurement/package/list/p104": {},
        "/api/procurement/package/get-pr/p101": {},
        "/api/procurement/package/k10102": {},
        "/api/procurement/package/extended/k10102": {},
        "/api/procurement/package/get-counter/p101": {},
        "/api/procurement/package/actual-cogs/p101": {},
        "/api/procurement/package/active-package-details/p101": {},
        "/api/procurement/event/list/p104": {},
        "/api/procurement/event/e1041": {},
        "/api/catalogue/material-master/categories": {},
        "/api/catalogue/material-master/sub-categories": {"category_id": "cat1"},
        "/api/catalogue/sku/list": {"searchQuery": "carpet"},
        "/api/catalogue/sku/details/FL-CPT-NY6": {},
    }
    for path, params in paths.items():
        assert any(pattern.fullmatch(path) for pattern in READ_ONLY_PATHS), path
        status, body = get(platform, path, **params)
        assert status == 200 and body not in (None, [], {}), path


def test_sample_platform_applies_sign_in_and_permissions():
    platform = SamplePlatform()
    assert get(platform, "/api/procurement/project", session="nobody")[0] == 401
    assert get(platform, "/api/procurement/boq/variation-sap-status/p105", session="qs")[0] == 403
    assert get(platform, "/api/procurement/package/k999")[0] == 404
    assert get(platform, "/api/procurement/boq/get-by-project/p103/summary") == (200, {})
    request = httpx.Request("POST", "http://sample/api/procurement/package/k10102",
                            headers={"cookie": f"{COOKIE}=admin-session", "x-csrf-token": CSRF})
    assert platform.handler(request).status_code == 405, "the stand-in is read-only"


def test_open_packages_and_requisitions_are_listed_apart():
    platform = SamplePlatform()
    _, open_packages = get(platform, "/api/procurement/package/list/p101")
    _, requisitions = get(platform, "/api/procurement/package/get-pr/p101")
    assert [p["name"] for p in open_packages["content"]] == ["Audio Visual Package"]
    assert requisitions["totalElements"] == 9
    assert sum(1 for p in requisitions["content"] if p.get("sapPONumber")) == 6


@pytest.mark.parametrize("user", sorted(USERS))
async def test_a_question_runs_end_to_end_on_the_sample_data(settings, user):
    def responder(role, messages, tools, tool_results):
        if not tool_results:
            return [tool_chunk(("search_projects", {"query": "Meridian"}))]
        return [text_chunk("Meridian Tech Park is in Bengaluru.")]

    agent = "procurement" if user == "procurement" else "qs"
    [result] = await ask_all([{"question": "Where is Meridian Tech Park?", "as": user}],
                             settings=settings, models=FakeModels(responder, route=[agent]))
    assert result["error"] is None
    assert result["answer"] == "Meridian Tech Park is in Bengaluru."
    assert result["agents"] == [agent] and result["tools"] == ["search_projects"]
    assert result["sources"]
