"""QS agent tools: inputs, headcount, eCatalog and estimation."""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..gateway import GatewayError
from .base import RecordId, SkuCode, ToolContext, ToolOutput, ToolSpec, count_by, pick, rows_of, total_of
from .common import C, P, fetch_project, page_info, sub_category_names


class ProjectRevisionArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")
    revision_id: RecordId = Field(description="Estimation revision id, from list_estimation_revisions.")


async def get_project_inputs(ctx: ToolContext, args: ProjectRevisionArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/project/parameter/all/{args.project_id}/{args.revision_id}")
    rows = [pick(row, "categoryName", "data", "updatedAt") for row in rows_of(payload)]
    return ToolOutput(
        data=rows, source="Project inputs (parameters)",
        computed={"categories": [r.get("categoryName") for r in rows if r.get("categoryName")]},
    )


class ProjectOnlyArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")


async def get_headcount(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    record = await fetch_project(ctx, args.project_id)
    details = record.get("projectDetails") if isinstance(record.get("projectDetails"), dict) else {}
    data = pick(details, "totalHeadCount", "headCountFromClient", "totalFloors",
                "totalProposedFloors", "floorNames", "workingType", "builtUpArea")
    data["carpetArea"] = record.get("carpetArea")
    if record.get("areaUnit"):
        data["areaUnit"] = record["areaUnit"]
    data["note"] = (
        "For counts by room type and floor, call get_room_headcount with an estimation "
        "revision id from list_estimation_revisions."
    )
    return ToolOutput(
        data=data, source=f"Headcount: {record.get('name') or args.project_id}",
        project={"id": record["id"], "name": record.get("name")},
    )


_FLOOR_PREFIX = re.compile(r"^floor(\d+)__(.+)$")


def _floor_and_category(item_category_id: Any) -> tuple[int, str]:
    """The platform stores floor 1 under the bare category id and floor N as `floorN__<category>`."""
    text = str(item_category_id or "")
    match = _FLOOR_PREFIX.match(text)
    return (int(match.group(1)), match.group(2)) if match else (1, text)


def _whole(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


async def get_room_headcount(ctx: ToolContext, args: ProjectRevisionArgs) -> ToolOutput:
    payload = await ctx.get(
        f"{P}/project/head-count/room-count-details/read-only/{args.project_id}/{args.revision_id}")
    rows: list[dict[str, Any]] = []
    for room in payload if isinstance(payload, list) else []:
        if not isinstance(room, dict):
            continue
        floor, category = _floor_and_category(room.get("itemCategoryId"))
        for detail in room.get("details") or []:
            if isinstance(detail, dict):
                rows.append({"floor": floor, "category": category, "roomType": detail.get("roomType"),
                             "roomCount": _whole(detail.get("roomCount")),
                             "quantity": _whole(detail.get("quantity"))})
    rows.sort(key=lambda r: (r["floor"], r["category"], str(r["roomType"] or "")))

    def totals(key: str) -> list[dict[str, Any]]:
        grouped: dict[Any, dict[str, int]] = {}
        for row in rows:
            bucket = grouped.setdefault(row[key], {"roomCount": 0, "quantity": 0})
            bucket["roomCount"] += row["roomCount"]
            bucket["quantity"] += row["quantity"]
        return [{key: name, **sums} for name, sums in sorted(grouped.items(), key=lambda item: str(item[0]))]

    per_floor: dict[tuple[int, str], dict[str, int]] = {}
    for row in rows:
        bucket = per_floor.setdefault((row["floor"], row["category"]), {"roomCount": 0, "quantity": 0})
        bucket["roomCount"] += row["roomCount"]
        bucket["quantity"] += row["quantity"]
    by_floor_and_category = [{"floor": floor, "category": category, **sums}
                             for (floor, category), sums in sorted(per_floor.items())]

    computed: dict[str, Any] = {
        "entries": len(rows),
        "total_room_count": sum(r["roomCount"] for r in rows),
        "total_quantity": sum(r["quantity"] for r in rows),
        "by_floor": totals("floor"),
        "by_category_all_floors": totals("category"),
        "by_floor_and_category": by_floor_and_category,
        "fields": "roomCount and quantity are reported exactly as recorded in the platform for each room type. "
                  "Use by_floor_and_category for one floor's categories; by_category_all_floors "
                  "sums every floor. Never add up the row list yourself: it may be truncated.",
    }
    if not rows:
        computed["note"] = "No room counts are saved for this revision."
    return ToolOutput(data=rows, source="Room-wise headcount", computed=computed)


async def list_estimation_revisions(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/estimation/revision/list/{args.project_id}")
    published_id = None
    try:
        project = await ctx.get(f"{P}/project/primary-details/{args.project_id}")
        if isinstance(project, dict):
            published_id = project.get("publishedEstimationRevisionId")
    except GatewayError:
        pass  # the revision list is still useful without the published marker
    rows = []
    for row in rows_of(payload):
        item = pick(row, "id", "name", "status", "revisionType", "layer", "counter", "parentId",
                    "discount", "freeze", "submittedToClient", "createdAt", "updatedAt")
        for key in ("createdUser", "lastUpdatedUser"):
            user = row.get(key) if isinstance(row, dict) else None
            if isinstance(user, dict) and user.get("name"):
                item[key] = user["name"]
        item["published"] = bool(published_id) and item.get("id") == published_id
        rows.append(item)
    return ToolOutput(
        data=rows, source="Estimation revisions",
        computed={"revisions": len(rows), "by_status": count_by(rows, "status"),
                  "published_revision_id": published_id,
                  "note": "Only revisions this user may view are listed."},
    )


class EstimationSummaryArgs(BaseModel):
    revision_id: RecordId = Field(description="Estimation revision id.")
    view: Literal["category", "room", "floor"] = Field(
        default="category",
        description="Breakdown: by cost category, by room type, or by floor.",
    )
    part_name: str | None = Field(
        default=None, max_length=120,
        description="Optional. Name of one part (as returned without this argument) to "
                    "include its SKU line items.",
    )


def _summary_parts(summary: Any, part_name: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    parts_raw = summary.get("parts") if isinstance(summary, dict) else None
    parts: list[dict[str, Any]] = []
    for part in parts_raw or []:
        if not isinstance(part, dict):
            continue
        item = pick(part, "name", "total", "totalSkus", "status")
        wanted = part_name and str(part.get("name", "")).strip().lower() == part_name.strip().lower()
        if wanted:
            item["items"] = [
                pick(line, "skuId", "itemId", "quantity", "bufferQuantity", "totalQuantity",
                     "sellingPrice", "targetPrice", "vendorAssignment")
                for line in part.get("items") or [] if isinstance(line, dict)
            ]
        parts.append(item)
    computed = {"parts": len(parts), "grand_total": total_of(parts, "total"),
                "total_skus": total_of(parts, "totalSkus")}
    return parts, computed


async def get_estimation_summary(ctx: ToolContext, args: EstimationSummaryArgs) -> ToolOutput:
    endpoint = {"category": "get-summary", "room": "get-room-summary", "floor": "get-floor-summary"}[args.view]
    payload = await ctx.get(f"{P}/estimation/{endpoint}/{args.revision_id}")
    source = f"Estimation summary by {args.view}"
    if payload is None or isinstance(payload, str):
        return ToolOutput(data={"message": "No estimation summary exists for this revision yet."}, source=source)

    if args.view == "floor":
        floors, grand = [], 0.0
        for floor in rows_of(payload):
            if not isinstance(floor, dict):
                continue
            parts, computed = _summary_parts(floor.get("summary"), args.part_name)
            grand += computed["grand_total"] or 0.0
            floors.append({**pick(floor, "floor", "floorIdentifier", "floorIndex"),
                           "floor_total": computed["grand_total"], "parts": parts})
        return ToolOutput(data=floors, source=source,
                          computed={"floors": len(floors), "grand_total": round(grand, 2)})

    parts, computed = _summary_parts(payload, args.part_name)
    data = {"summaryStatus": payload.get("status") if isinstance(payload, dict) else None, "parts": parts}
    return ToolOutput(data=data, source=source, computed=computed)


class CatalogSelectionArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")
    sub_category_id: RecordId = Field(
        description="Material sub-category id, from list_material_categories."
    )
    revision_id: RecordId = Field(description="Estimation revision id.")


async def get_catalog_selection(ctx: ToolContext, args: CatalogSelectionArgs) -> ToolOutput:
    # `revisionId` is always sent: without it the platform would create a revision as a side effect.
    payload = await ctx.get(
        f"{P}/e-catalog/get-subcategory-item-details/{args.project_id}/{args.sub_category_id}",
        revisionId=args.revision_id,
    )
    rows = [
        pick(row, "skuId", "itemId", "itemCategoryId", "quantity", "bufferQuantity",
             "totalQuantity", "sellingPrice", "targetPrice", "vendorAssignment")
        for row in rows_of(payload)
    ]
    names = await sub_category_names(ctx)
    label = names.get(args.sub_category_id, args.sub_category_id)
    return ToolOutput(
        data=rows, source=f"eCatalog selection: {label}",
        computed={"sku_lines": len(rows), "total_quantity": total_of(rows, "totalQuantity")},
    )


class SearchSkusArgs(BaseModel):
    query: str = Field(min_length=2, max_length=80,
                       description="Text to match in SKU name, code or description.")
    page: int = Field(default=0, ge=0, le=50, description="Zero-based results page.")


async def search_skus(ctx: ToolContext, args: SearchSkusArgs) -> ToolOutput:
    payload = await ctx.get(f"{C}/sku/list", searchQuery=args.query, pageNo=args.page, pageSize=15)
    rows = [pick(row, "id", "name", "code", "description", "UOM", "status", "basicPrice",
                 "cogsPrice", "gsvPrice", "nsv") for row in rows_of(payload)]
    return ToolOutput(data=rows, source=f"SKU search: “{args.query}”", computed=page_info(payload, len(rows)))


class SkuArgs(BaseModel):
    sku: SkuCode = Field(description="SKU code or SKU id.")


async def get_sku(ctx: ToolContext, args: SkuArgs) -> ToolOutput:
    payload = await ctx.get(f"{C}/sku/details/{args.sku}")
    if not isinstance(payload, dict):
        raise GatewayError("No SKU with that code or id was found in the platform.", status=404)
    data = pick(payload, "id", "name", "code", "description", "UOM", "status", "basicPrice",
                "cogsPrice", "gsvPrice", "nsv", "hsnCode", "make", "skuPrices")
    for key in ("category", "subCategory", "itemCategory", "item"):
        value = payload.get(key)
        if isinstance(value, dict) and value.get("name"):
            data[key] = value["name"]
        elif isinstance(value, str) and value:
            data[key] = value
    return ToolOutput(data=data, source=f"SKU: {payload.get('code') or args.sku}")


GET_PROJECT_INPUTS = ToolSpec(
    name="get_project_inputs",
    description=(
        "Read the inputs (parameters) captured for a project revision, grouped by "
        "category. Needs a revision id; call list_estimation_revisions first if unknown."
    ),
    args_model=ProjectRevisionArgs, handler=get_project_inputs, activity="Reading project inputs",
)

GET_HEADCOUNT = ToolSpec(
    name="get_headcount",
    description=(
        "Read a project's headcount: total headcount, the headcount supplied by the "
        "client, floors and working type."
    ),
    args_model=ProjectOnlyArgs, handler=get_headcount, activity="Reading headcount",
)

GET_ROOM_HEADCOUNT = ToolSpec(
    name="get_room_headcount",
    description=(
        "Read the room-wise headcount of an estimation revision: for each floor and room "
        "category, the room types with their room count and quantity, plus totals by "
        "floor, by category across all floors, and by category within each floor. Needs a revision id from list_estimation_revisions."
    ),
    args_model=ProjectRevisionArgs, handler=get_room_headcount, activity="Reading room-wise headcount",
)

LIST_ESTIMATION_REVISIONS = ToolSpec(
    name="list_estimation_revisions",
    description=(
        "List a project's estimation revisions with status, type and who last updated "
        "them, and mark which one is published. Use it to obtain a revision id."
    ),
    args_model=ProjectOnlyArgs, handler=list_estimation_revisions,
    activity="Reading estimation revisions",
)

GET_ESTIMATION_SUMMARY = ToolSpec(
    name="get_estimation_summary",
    description=(
        "Read the estimation totals for a revision, broken down by cost category, room "
        "type or floor, with a grand total computed in code. Pass part_name to also get "
        "the SKU lines of one part."
    ),
    args_model=EstimationSummaryArgs, handler=get_estimation_summary,
    activity="Reading the estimation summary",
)

GET_CATALOG_SELECTION = ToolSpec(
    name="get_catalog_selection",
    description=(
        "Read the eCatalog SKUs selected for a project revision within one material "
        "sub-category: SKU, quantities, selling and target price."
    ),
    args_model=CatalogSelectionArgs, handler=get_catalog_selection,
    activity="Reading the eCatalog selection",
)

SEARCH_SKUS = ToolSpec(
    name="search_skus",
    description="Search the SKU master by name, code or description. Returns prices and UOM.",
    args_model=SearchSkusArgs, handler=search_skus, activity="Searching the SKU master",
)

GET_SKU = ToolSpec(
    name="get_sku",
    description="Read one SKU by code or id: prices, UOM, category hierarchy and price list.",
    args_model=SkuArgs, handler=get_sku, activity="Reading SKU details",
)
