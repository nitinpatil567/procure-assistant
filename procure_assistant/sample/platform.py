"""The sample dataset served the way the platform gateway would serve it.

`SamplePlatform` answers the same read-only paths the agents' tools call, from the JSON
files in ``data/``. Every project, vendor, person, price and document number in those
files is invented (see ``scripts/build_sample_data.py``).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx

from ..evals.simulated import SimulatedPlatform

DATA_DIR = Path(__file__).with_name("data")
P, C = "/api/procurement", "/api/catalogue"

#: Sign-in names for the sample: each has the permissions of one kind of user.
USERS = {
    "qs": (11, ["qs-manager"], "Priya Nair"),
    "procurement": (22, ["procurement-manager"], "Arjun Mehta"),
    "admin": (33, ["super-admin"], "Sam Okafor"),
}
_OPEN = {"CREATED", "REJECTED", "CANCELLED"}


def load_dataset() -> dict[str, Any]:
    return {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in sorted(DATA_DIR.glob("*.json"))}


def _page(rows: list[Any], request: httpx.Request) -> dict[str, Any]:
    params = request.url.params
    size = max(1, int(params.get("pageSize") or 50))
    number = max(0, int(params.get("pageNo") or 0))
    pages = max(1, -(-len(rows) // size))
    return {"content": rows[number * size:(number + 1) * size], "totalElements": len(rows),
            "totalPages": pages, "number": number, "last": number >= pages - 1}


def _listing(package: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in package.items() if k not in ("items", "poDetails")}


class SamplePlatform(SimulatedPlatform):
    """A read-only stand-in for the platform, holding the sample dataset."""

    def __init__(self, dataset: dict[str, Any] | None = None) -> None:
        super().__init__()
        self.data = dataset or load_dataset()
        for session, (user_id, permissions, name) in USERS.items():
            self.add_user(f"{session}-session", user_id, permissions, name)
        self._routes: list[tuple[re.Pattern[str], Any]] = []
        self._build()

    # ── routing ───────────────────────────────────────────────────────────────────
    def _add(self, pattern: str, answer: Any) -> None:
        self._routes.append((re.compile(pattern), answer))

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.startswith(("/api/session", "/api/authentication")):
            return super().handler(request)
        for pattern, answer in self._routes:
            match = pattern.fullmatch(path)
            if match:
                self.routes[path] = (lambda req, a=answer, m=match: a(req, *m.groups())) if callable(answer) else answer
                break
        else:
            # Signed-in callers get "no such record"; the base class still rejects the rest.
            self.routes[path] = httpx.Response(404, json={"message": "No such record"})
        try:
            return super().handler(request)
        finally:
            self.routes.pop(path, None)

    def _is_admin(self, request: httpx.Request) -> bool:
        user = self.sessions.get(self._session(request) or "", {})
        return any(p.get("authority") == "super-admin" for p in user.get("permissions", []))

    # ── the dataset as platform responses ─────────────────────────────────────────
    def _build(self) -> None:
        data = self.data
        projects = {p["id"]: p for p in data["projects"]}
        skus = {s["code"]: s for s in data["catalogue"]["skus"]}
        packages = {p["id"]: (pid, p) for pid, rows in data["packages"].items() for p in rows}
        events = {e["id"]: e for rows in data["events"].values() for e in rows}
        missing = httpx.Response(404, json={"message": "No such record"})

        def search(request: httpx.Request) -> dict[str, Any]:
            needle = (request.url.params.get("searchQuery") or "").strip().lower()
            column = "updatedAt" if "updat" in (request.url.params.get("sortByColumn") or "").lower() else "createdAt"
            rows = [{k: v for k, v in p.items() if k != "projectDetails"}
                    for p in projects.values() if needle in p["name"].lower()]
            rows.sort(key=lambda p: p[column], reverse=True)
            return _page(rows, request)

        self._add(f"{P}/project(?:/list)?", search)
        self._add(f"{P}/project/(?:primary-details|project-with-details)/([^/]+)",
                  lambda request, pid: projects.get(pid) or missing)

        def of_revision(key: str):
            def read(request: httpx.Request, *ids: str) -> Any:
                rid = ids[-1]
                for pid, estimation in data["estimations"].items():
                    if rid in estimation["summaries"] and (len(ids) == 1 or ids[0] == pid):
                        return estimation["summaries"][rid][key]
                return missing
            return read

        self._add(f"{P}/project/parameter/all/([^/]+)/([^/]+)", of_revision("inputs"))
        self._add(f"{P}/project/head-count/room-count-details/read-only/([^/]+)/([^/]+)", of_revision("roomHeadcount"))
        self._add(f"{P}/estimation/revision/list/([^/]+)",
                  lambda request, pid: data["estimations"].get(pid, {}).get("revisions", []))
        self._add(f"{P}/estimation/get-summary/([^/]+)", of_revision("category"))
        self._add(f"{P}/estimation/get-room-summary/([^/]+)", of_revision("room"))
        self._add(f"{P}/estimation/get-floor-summary/([^/]+)", of_revision("floor"))

        def selection(request: httpx.Request, pid: str, sub: str) -> Any:
            rid = request.url.params.get("revisionId")
            summaries = data["estimations"].get(pid, {}).get("summaries", {})
            return summaries[rid]["catalogSelection"].get(sub, []) if rid in summaries else missing

        self._add(f"{P}/e-catalog/get-subcategory-item-details/([^/]+)/([^/]+)", selection)

        # BOQ
        self._add(f"{P}/boq/get-by-project/([^/]+)/summary",
                  lambda request, pid: data["boq"].get(pid, {}).get("summary", {}))
        self._add(f"{P}/boq/get-total-gsv/([^/]+)", lambda request, pid: data["boq"].get(pid, {}).get("totalGsv", 0))
        self._add(f"{P}/boq/item-aggregates/([^/]+)",
                  lambda request, pid: data["boq"].get(pid, {}).get("aggregates", []))
        self._add(f"{P}/boq/item-aggregates/([^/]+)/sub-category/([^/]+)",
                  lambda request, pid, sub: [row for row in data["boq"].get(pid, {}).get("aggregates", [])
                                             if row["materialSubCategoryId"] == sub])
        self._add(f"{P}/boq/sync-errors/([^/]+)",
                  lambda request, pid: data["sap"].get(pid, {}).get("syncErrors", []))
        self._add(f"{P}/boq/variation-sap-status/([^/]+)",
                  lambda request, pid: data["sap"].get(pid, {}).get("variations", []) if self._is_admin(request)
                  else httpx.Response(403, json={"message": "Not permitted"}))

        # Packages and purchase requisitions
        def listing(open_only: bool):
            def read(request: httpx.Request, pid: str) -> dict[str, Any]:
                rows = [_listing(p) for p in data["packages"].get(pid, []) if (p["status"] in _OPEN) == open_only]
                return _page(rows, request)
            return read

        self._add(f"{P}/package/list/([^/]+)", listing(True))
        self._add(f"{P}/package/get-pr/([^/]+)", listing(False))

        def package(extended: bool):
            def read(request: httpx.Request, package_id: str) -> Any:
                if package_id not in packages:
                    return missing
                record = packages[package_id][1]
                return record if extended else {k: v for k, v in record.items() if k != "poDetails"}
            return read

        self._add(f"{P}/package/extended/([^/]+)", package(True))

        def overview(request: httpx.Request, pid: str) -> list[dict[str, Any]]:
            rows = []
            for p in data["packages"].get(pid, []):
                vendor = p.get("vendor") or {}
                gsv, qs, proc = p["total"], p["qsCogs"], p["totalCogs"]
                rows.append({"category": p["category"], "packageId": p["id"], "packageName": p["name"],
                             "status": p["status"], "vendorName": vendor.get("name"), "vendorCity": vendor.get("city"),
                             "sapPoNumber": p.get("sapPONumber"), "gsv": gsv, "qsCogs": qs, "qsNsv": gsv - qs,
                             "qsNsvPercentage": round((gsv - qs) / gsv * 100, 2), "procCogs": proc,
                             "procNsv": gsv - proc, "procNsvPercentage": round((gsv - proc) / gsv * 100, 2)})
            return rows

        self._add(f"{P}/package/active-package-details/([^/]+)", overview)
        self._add(f"{P}/package/get-counter/([^/]+)", lambda request, pid: {
            "created": sum(1 for p in data["packages"].get(pid, []) if p["status"] in _OPEN),
            "event": len(data["events"].get(pid, []))})

        def actual_cogs(request: httpx.Request, pid: str) -> Any:
            rows = [p for p in data["packages"].get(pid, []) if p.get("vendor")]
            if not rows:
                return httpx.Response(200, content=b"null", headers={"content-type": "application/json"})
            categories = [{"category": p["category"], "qsCogs": p["qsCogs"], "actualCogs": p["totalCogs"],
                           "variance": p["totalCogs"] - p["qsCogs"]} for p in rows]
            return {"categories": categories, "totalQsCogs": sum(c["qsCogs"] for c in categories),
                    "totalActualCogs": sum(c["actualCogs"] for c in categories),
                    "note": "Variance is actual minus QS cost: negative is a saving."}

        self._add(f"{P}/package/actual-cogs/([^/]+)", actual_cogs)
        self._add(f"{P}/package/([^/]+)", package(False))

        # Sourcing events
        self._add(f"{P}/event/list/([^/]+)", lambda request, pid: _page(
            [{k: v for k, v in e.items() if k not in ("eventVendors", "eventPackages")}
             for e in data["events"].get(pid, [])], request))
        self._add(f"{P}/event/([^/]+)", lambda request, event_id: events.get(event_id) or missing)

        # Catalogue
        self._add(f"{C}/material-master/categories", data["catalogue"]["categories"])
        self._add(f"{C}/material-master/sub-categories", lambda request: data["catalogue"]["subCategories"].get(
            request.url.params.get("category_id") or request.url.params.get("categoryId") or "", []))

        def sku_search(request: httpx.Request) -> dict[str, Any]:
            words = (request.url.params.get("searchQuery") or "").lower().split()
            rows = [s for s in skus.values()
                    if all(w in f"{s['code']} {s['name']} {s['description']}".lower() for w in words)]
            return _page(rows, request)

        self._add(f"{C}/sku/list", sku_search)
        self._add(f"{C}/sku/details/([^/]+)", lambda request, code: skus.get(code) or missing)
