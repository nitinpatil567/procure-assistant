"""Tools shared by both agents: finding a project and reading its details."""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ..gateway import GatewayError
from .base import RecordId, ToolContext, ToolOutput, ToolSpec, pick, rows_of

P = "/api/procurement"
C = "/api/catalogue"

_PROJECT_FIELDS = (
    "id", "name", "location", "projectStudio", "country", "currencyCode", "estimationType",
    "stage", "status", "carpetArea", "areaUnit", "wbsCode",
    "publishedEstimationRevisionId", "projectGSV", "projectCOGS", "projectNSV", "createdAt",
)


def page_info(payload: Any, shown: int) -> dict[str, Any]:
    """Counts for a Spring `Page` response, so the model never has to infer them."""
    info: dict[str, Any] = {"records_shown": shown}
    if isinstance(payload, dict) and "totalElements" in payload:
        info["total_records"] = payload.get("totalElements")
        info["page"] = payload.get("number", 0)
        info["total_pages"] = payload.get("totalPages")
        info["more_pages_available"] = not payload.get("last", True)
    return info


_PROJECT_SORT = {"created": "id", "updated": "updatedAt"}


class SearchProjectsArgs(BaseModel):
    query: str = Field(
        default="", max_length=80,
        description="Part of the project name to search for (name match only). Leave "
                    "empty to list projects without filtering, for example the most recent.",
    )
    limit: int = Field(default=10, ge=1, le=25, description="How many projects to return.")
    sort_by: Literal["created", "updated"] = Field(
        default="created",
        description="Order, newest first: by creation date or by last-updated date.",
    )
    page: int = Field(default=0, ge=0, le=50, description="Zero-based results page.")

    @field_validator("query")
    @classmethod
    def _clean_query(cls, value: str) -> str:
        value = " ".join(value.split())
        if len(value) == 1:
            raise ValueError("search text must be at least 2 characters, or empty to list projects")
        return value


async def search_projects(ctx: ToolContext, args: SearchProjectsArgs) -> ToolOutput:
    # `searchQuery` is mandatory on the platform endpoint; an empty value lists every
    # non-archived project. Sorting on `id` is creation order.
    payload = await ctx.get(
        f"{P}/project", searchQuery=args.query, pageNo=args.page, pageSize=args.limit,
        sort="DESC", sortByColumn=_PROJECT_SORT[args.sort_by],
    )
    rows = [pick(row, *_PROJECT_FIELDS) for row in rows_of(payload)]
    project = None
    if args.query and len(rows) == 1 and args.page == 0 and rows[0].get("id"):
        project = {"id": rows[0]["id"], "name": rows[0].get("name")}
    computed = page_info(payload, len(rows))
    computed["order"] = (
        "Newest first by creation date." if args.sort_by == "created"
        else "Newest first by last-updated date. Some platform changes do not refresh this date."
    )
    computed["scope"] = "Archived projects are excluded."
    source = f"Project search: “{args.query}”" if args.query else f"Projects, most recently {args.sort_by}"
    return ToolOutput(data=rows, source=source, project=project, computed=computed)


class ProjectArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id, as returned by search_projects.")


async def fetch_project(ctx: ToolContext, project_id: str) -> dict[str, Any]:
    """Project with its details; falls back to the primary record when details are absent."""
    try:
        record = await ctx.get(f"{P}/project/project-with-details/{project_id}")
    except GatewayError as exc:
        if exc.status is None or exc.status < 500:
            raise
        record = await ctx.get(f"{P}/project/primary-details/{project_id}")
    if not isinstance(record, dict) or not record.get("id"):
        raise GatewayError("No project with that id was found in the platform.", status=404)
    return record


async def get_project(ctx: ToolContext, args: ProjectArgs) -> ToolOutput:
    record = await fetch_project(ctx, args.project_id)
    data = pick(record, *_PROJECT_FIELDS)
    details = record.get("projectDetails")
    if isinstance(details, dict):
        data["details"] = {k: v for k, v in details.items() if k != "id"}
    return ToolOutput(
        data=data, source=f"Project details: {record.get('name') or args.project_id}",
        project={"id": record["id"], "name": record.get("name")},
    )


# ── Master data: material category names ─────────────────────────────────────
# Category names are shared reference data, not project data, so a short-lived
# process cache avoids repeating the same lookups on every question.

_SUB_CATEGORY_TTL = 600.0
_sub_category_cache: dict[str, Any] = {"at": 0.0, "names": {}}


async def sub_category_names(ctx: ToolContext) -> dict[str, str]:
    """Map of material sub-category id → "Category / Sub-category". Best effort."""
    now = time.monotonic()
    if _sub_category_cache["names"] and now - _sub_category_cache["at"] < _SUB_CATEGORY_TTL:
        return _sub_category_cache["names"]
    names: dict[str, str] = {}
    try:
        categories = await ctx.get(f"{C}/material-master/categories")
        for category in rows_of(categories)[:60]:
            if not isinstance(category, dict) or not category.get("id"):
                continue
            subs = await ctx.get(f"{C}/material-master/sub-categories", category_id=category["id"])
            for sub in rows_of(subs):
                if isinstance(sub, dict) and sub.get("id"):
                    names[str(sub["id"])] = f"{category.get('name', '')} / {sub.get('name', '')}".strip(" /")
    except GatewayError:
        return _sub_category_cache["names"]  # stale names beat none; ids are still shown
    if names:
        _sub_category_cache.update(at=now, names=names)
    return names


def reset_master_data_cache() -> None:
    _sub_category_cache.update(at=0.0, names={})


class NoArgs(BaseModel):
    pass


async def list_material_categories(ctx: ToolContext, args: NoArgs) -> ToolOutput:
    names = await sub_category_names(ctx)
    data = [{"subCategoryId": key, "name": value} for key, value in sorted(names.items(), key=lambda i: i[1])]
    return ToolOutput(data=data, source="Material categories", computed={"sub_categories": len(data)})


SEARCH_PROJECTS = ToolSpec(
    name="search_projects",
    description=(
        "Find platform projects by name, or list projects when no name is given (for example "
        "the most recently created or updated). Returns id, location, stage, status and "
        "headline GSV/COGS/NSV. Use this first whenever the project id is not already "
        "known. Name search matches the project name only."
    ),
    args_model=SearchProjectsArgs, handler=search_projects, activity="Searching projects",
)

GET_PROJECT = ToolSpec(
    name="get_project",
    description=(
        "Read one project with its details: areas, floors and floor names, location, "
        "studio, currency, stage and status, total headcount, commercial rates and "
        "charges, WBS code, and the published estimation revision id."
    ),
    args_model=ProjectArgs, handler=get_project, activity="Reading project details",
)

LIST_MATERIAL_CATEGORIES = ToolSpec(
    name="list_material_categories",
    description=(
        "List material categories and sub-categories with their ids. Use it to turn a "
        "category name (for example 'Flooring') into the sub_category_id other tools need."
    ),
    args_model=NoArgs, handler=list_material_categories, activity="Reading material categories",
)
