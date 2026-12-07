"""Procurement agent tools: BOQ, packages, events, PRs and SAP state."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from ..gateway import Forbidden, GatewayError
from .base import (
    RecordId, ToolContext, ToolOutput, ToolSpec, count_by, number, pick, rows_of, total_of,
)
from .common import P, page_info, sub_category_names

_PACKAGE_FIELDS = (
    "id", "name", "status", "type", "prType", "total", "totalCogs", "totalNsv",
    "sapPurchaseRequest", "sapPONumber", "prCreatedAt", "createdAt", "updatedAt",
)


def _named(value: Any) -> Any:
    """Vendors and entities arrive as objects; the name is what a reader needs."""
    if isinstance(value, dict):
        return value.get("name") or value.get("vendorName") or value.get("id")
    return value


def _package_row(row: Any) -> dict[str, Any]:
    item = pick(row, *_PACKAGE_FIELDS)
    if isinstance(row, dict):
        for key in ("vendor", "entity"):
            name = _named(row.get(key))
            if name:
                item[key] = name
    return item


def _package_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "by_status": count_by(rows, "status"),
        "sum_total_on_this_page": total_of(rows, "total"),
        "sum_total_cogs_on_this_page": total_of(rows, "totalCogs"),
        "with_sap_po_number": sum(1 for r in rows if r.get("sapPONumber")),
        "with_sap_purchase_request": sum(1 for r in rows if r.get("sapPurchaseRequest")),
    }


class ProjectOnlyArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")


class ProjectPageArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")
    page: int = Field(default=0, ge=0, le=100, description="Zero-based results page (50 per page).")


# ── BOQ ──────────────────────────────────────────────────────────────────────

async def get_boq_summary(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    summary = await ctx.get(f"{P}/boq/get-by-project/{args.project_id}/summary")
    if not isinstance(summary, dict) or not summary.get("id"):
        return ToolOutput(data={"message": "This project has no active BOQ yet."}, source="BOQ summary")
    names = await sub_category_names(ctx)
    data = pick(summary, "id", "status", "revisionNumber", "floorTracked", "variationEnabled",
                "estimateId", "createdAt", "updatedAt")
    data["subCategories"] = [names.get(str(s), str(s)) for s in summary.get("subCategoryIds") or []]
    data["floors"] = [pick(f, "floorIndex", "floor", "floorIdentifier", "name") or f
                      for f in summary.get("floors") or []]

    computed: dict[str, Any] = {}
    try:
        computed["total_gsv"] = number(await ctx.get(f"{P}/boq/get-total-gsv/{args.project_id}"))
    except GatewayError:
        computed["total_gsv"] = None
    try:
        aggregates = rows_of(await ctx.get(f"{P}/boq/item-aggregates/{args.project_id}", boqId=summary["id"]))
        computed.update(
            items=len(aggregates),
            sku_lines=total_of(aggregates, "skuCount"),
            total_amount=total_of(aggregates, "totalAmount"),
            remaining_amount=total_of(aggregates, "remainingAmount"),
            cogs_amount=total_of(aggregates, "cogsAmount"),
        )
    except GatewayError:
        pass
    return ToolOutput(data=data, source="BOQ summary", computed=computed)


class BoqItemsArgs(BaseModel):
    project_id: RecordId = Field(description="Platform project id.")
    sub_category_id: RecordId | None = Field(
        default=None,
        description="Optional material sub-category id to limit the items to one category.",
    )


async def get_boq_items(ctx: ToolContext, args: BoqItemsArgs) -> ToolOutput:
    path = f"{P}/boq/item-aggregates/{args.project_id}"
    if args.sub_category_id:
        path += f"/sub-category/{args.sub_category_id}"
    aggregates = rows_of(await ctx.get(path))
    names = await sub_category_names(ctx)
    rows = []
    for row in aggregates:
        item = pick(row, "itemId", "itemCategoryId", "skuCount", "totalQuantity", "totalAmount",
                    "remainingQuantity", "remainingAmount", "cogsAmount", "freezeGsvAmount")
        sub_id = row.get("materialSubCategoryId") if isinstance(row, dict) else None
        if sub_id:
            item["subCategory"] = names.get(str(sub_id), str(sub_id))
        rows.append(item)
    rows.sort(key=lambda r: -(number(r.get("totalAmount")) or 0.0))

    by_category: dict[str, float] = {}
    for row in rows:
        key = row.get("subCategory", "UNSPECIFIED")
        by_category[key] = round(by_category.get(key, 0.0) + (number(row.get("totalAmount")) or 0.0), 2)
    return ToolOutput(
        data=rows, source="BOQ items (aggregated per item)",
        computed={
            "items": len(rows), "sku_lines": total_of(rows, "skuCount"),
            "total_amount": total_of(rows, "totalAmount"),
            "remaining_amount": total_of(rows, "remainingAmount"),
            "cogs_amount": total_of(rows, "cogsAmount"),
            "total_amount_by_sub_category": dict(sorted(by_category.items(), key=lambda i: -i[1])),
            "order": "Items are sorted by total amount, highest first.",
        },
    )


# ── Packages and PRs ─────────────────────────────────────────────────────────

async def list_packages(ctx: ToolContext, args: ProjectPageArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/package/list/{args.project_id}", pageNo=args.page, pageSize=50)
    rows = [_package_row(row) for row in rows_of(payload)]
    return ToolOutput(
        data=rows, source="Open packages",
        computed={**page_info(payload, len(rows)), **_package_totals(rows),
                  "scope": "Packages not yet raised as PRs (created, rejected, cancelled or "
                           "recently revoked). PRs are listed by list_purchase_requisitions."},
    )


async def list_purchase_requisitions(ctx: ToolContext, args: ProjectPageArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/package/get-pr/{args.project_id}", pageNo=args.page, pageSize=50)
    rows = [_package_row(row) for row in rows_of(payload)]
    return ToolOutput(
        data=rows, source="Purchase requisitions",
        computed={**page_info(payload, len(rows)), **_package_totals(rows),
                  "scope": "Packages in PR, approval-pending, approval-rejected, in-approval "
                           "or closed status."},
    )


class PackageArgs(BaseModel):
    package_id: RecordId = Field(description="Package (or PR) id, from a package listing.")
    include_po_details: bool = Field(
        default=False, description="Also fetch the SAP purchase order details for this package.",
    )


async def get_package(ctx: ToolContext, args: PackageArgs) -> ToolOutput:
    segment = "extended/" if args.include_po_details else ""
    payload = await ctx.get(f"{P}/package/{segment}{args.package_id}")
    if not isinstance(payload, dict) or not payload.get("id"):
        raise GatewayError("No package with that id was found in the platform.", status=404)
    data = _package_row(payload)
    items = []
    for row in payload.get("items") or []:
        if not isinstance(row, dict):
            continue
        item = pick(row, "quantity", "bufferQuantity", "totalQuantity", "gsv", "cogsPrice",
                    "total", "totalCogs")
        detail = row.get("itemDetail")
        if isinstance(detail, dict):
            item.update(pick(detail, "skuId"))
            sku = detail.get("sku")
            if isinstance(sku, dict):
                item.update({k: v for k, v in (("skuCode", sku.get("code")), ("skuName", sku.get("name"))) if v})
        items.append(item)
    data["items"] = items
    if args.include_po_details and payload.get("poDetails"):
        data["poDetails"] = payload["poDetails"]
    return ToolOutput(
        data=data, source=f"Package: {payload.get('name') or args.package_id}",
        computed={"line_items": len(items), "items_total": total_of(items, "total"),
                  "items_total_cogs": total_of(items, "totalCogs")},
    )


async def get_package_overview(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/package/active-package-details/{args.project_id}")
    rows = [
        pick(row, "category", "packageId", "packageName", "status", "vendorName", "vendorCity",
             "sapPoNumber", "gsv", "qsCogs", "qsNsv", "qsNsvPercentage", "procCogs", "procNsv",
             "procNsvPercentage")
        for row in rows_of(payload)
    ]
    computed: dict[str, Any] = {
        "rows": len(rows), "by_status": count_by(rows, "status"),
        "total_gsv": total_of(rows, "gsv"), "total_qs_cogs": total_of(rows, "qsCogs"),
        "total_procurement_cogs": total_of(rows, "procCogs"),
        "with_sap_po_number": sum(1 for r in rows if r.get("sapPoNumber")),
    }
    try:
        counter = await ctx.get(f"{P}/package/get-counter/{args.project_id}")
        if isinstance(counter, dict):
            computed["open_package_count"] = counter.get("created")
            computed["event_count_visible_to_user"] = counter.get("event")
    except GatewayError:
        pass
    return ToolOutput(data=rows, source="Active packages by category", computed=computed)


async def get_actual_cogs(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/package/actual-cogs/{args.project_id}")
    if not isinstance(payload, dict):
        return ToolOutput(data={"message": "No procurement cost data is available yet."},
                          source="Actual COGS")
    return ToolOutput(data=payload, source="Actual COGS by category")


# ── Events ───────────────────────────────────────────────────────────────────

_EVENT_FIELDS = ("id", "name", "status", "startDate", "endDate", "sealedBid", "totalVendors",
                 "totalResponse", "currentRevision", "createdAt")


async def list_events(ctx: ToolContext, args: ProjectPageArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/event/list/{args.project_id}", pageNo=args.page, pageSize=50)
    rows = [pick(row, *_EVENT_FIELDS) for row in rows_of(payload)]
    return ToolOutput(
        data=rows, source="Sourcing events",
        computed={**page_info(payload, len(rows)), "by_status": count_by(rows, "status"),
                  "note": "Only events this user may view are listed."},
    )


class EventArgs(BaseModel):
    event_id: RecordId = Field(description="Event id, from list_events.")


async def get_event(ctx: ToolContext, args: EventArgs) -> ToolOutput:
    payload = await ctx.get(f"{P}/event/{args.event_id}")
    if not isinstance(payload, dict) or not payload.get("id"):
        raise GatewayError("No event with that id was found in the platform.", status=404)
    data = pick(payload, *_EVENT_FIELDS)
    vendors = []
    for row in payload.get("eventVendors") or []:
        if isinstance(row, dict):
            vendor = pick(row, "status", "vendorId", "submittedAt", "total")
            name = _named(row.get("vendor")) or row.get("vendorName")
            if name:
                vendor["vendor"] = name
            vendors.append(vendor)
    data["vendors"] = vendors
    data["packages"] = [pick(row, "id", "name", "status", "total", "totalCogs")
                        for row in payload.get("eventPackages") or [] if isinstance(row, dict)]
    return ToolOutput(
        data=data, source=f"Event: {payload.get('name') or args.event_id}",
        computed={"vendors_invited": len(vendors), "vendors_by_status": count_by(vendors, "status"),
                  "packages": len(data["packages"])},
    )


# ── SAP ──────────────────────────────────────────────────────────────────────

async def get_sap_sync_status(ctx: ToolContext, args: ProjectOnlyArgs) -> ToolOutput:
    data: dict[str, Any] = {}
    try:
        data["boq_sync_errors"] = await ctx.get(f"{P}/boq/sync-errors/{args.project_id}")
    except Forbidden:
        raise
    except GatewayError as exc:
        data["boq_sync_errors"] = {"unavailable": exc.user_message}
    try:
        data["change_order_sync"] = await ctx.get(f"{P}/boq/variation-sap-status/{args.project_id}")
    except Forbidden:
        data["change_order_sync"] = {
            "unavailable": "Change-order SAP sync status is restricted to super-admin users."
        }
    except GatewayError as exc:
        data["change_order_sync"] = {"unavailable": exc.user_message}
    data["note"] = ("PR and PO numbers per package are on the package records: use "
                    "list_purchase_requisitions, or get_package with include_po_details.")
    return ToolOutput(data=data, source="SAP sync status")


GET_BOQ_SUMMARY = ToolSpec(
    name="get_boq_summary",
    description=(
        "Read the active BOQ header for a project: status, revision number, floors, "
        "categories covered, with total GSV, total amount, remaining amount and COGS "
        "computed in code."
    ),
    args_model=ProjectOnlyArgs, handler=get_boq_summary, activity="Reading the BOQ summary",
)

GET_BOQ_ITEMS = ToolSpec(
    name="get_boq_items",
    description=(
        "Read BOQ items aggregated per item, with quantities, amounts, remaining "
        "(un-packaged) quantity and COGS, plus totals per category. Optionally limited "
        "to one material sub-category."
    ),
    args_model=BoqItemsArgs, handler=get_boq_items, activity="Reading BOQ items",
)

LIST_PACKAGES = ToolSpec(
    name="list_packages",
    description=(
        "List a project's open packages (not yet raised as PRs) with status, totals and "
        "vendor, and counts by status."
    ),
    args_model=ProjectPageArgs, handler=list_packages, activity="Reading packages",
)

LIST_PURCHASE_REQUISITIONS = ToolSpec(
    name="list_purchase_requisitions",
    description=(
        "List a project's purchase requisitions (packages in PR or approval states, and "
        "closed ones) with status, totals, vendor, SAP PR number and SAP PO number."
    ),
    args_model=ProjectPageArgs, handler=list_purchase_requisitions,
    activity="Reading purchase requisitions",
)

GET_PACKAGE = ToolSpec(
    name="get_package",
    description=(
        "Read one package or PR with its line items. Set include_po_details to also "
        "read its SAP purchase order details."
    ),
    args_model=PackageArgs, handler=get_package, activity="Reading package details",
)

GET_PACKAGE_OVERVIEW = ToolSpec(
    name="get_package_overview",
    description=(
        "Read the project's active packages by category with vendor, status, SAP PO "
        "number, GSV, and QS versus procurement COGS and NSV. Best for a project-level "
        "procurement status or margin overview."
    ),
    args_model=ProjectOnlyArgs, handler=get_package_overview,
    activity="Reading the package overview",
)

GET_ACTUAL_COGS = ToolSpec(
    name="get_actual_cogs",
    description="Read actual procurement COGS and GSV per category and in total for a project.",
    args_model=ProjectOnlyArgs, handler=get_actual_cogs, activity="Reading actual COGS",
)

LIST_EVENTS = ToolSpec(
    name="list_events",
    description="List a project's sourcing (bid) events with status, dates and vendor response counts.",
    args_model=ProjectPageArgs, handler=list_events, activity="Reading sourcing events",
)

GET_EVENT = ToolSpec(
    name="get_event",
    description="Read one sourcing event with its invited vendors, their status, and its packages.",
    args_model=EventArgs, handler=get_event, activity="Reading event details",
)

GET_SAP_SYNC_STATUS = ToolSpec(
    name="get_sap_sync_status",
    description=(
        "Read SAP sync state for a project's BOQ: sync errors, and change-order sync "
        "status (pending, failed, synced)."
    ),
    args_model=ProjectOnlyArgs, handler=get_sap_sync_status, activity="Checking SAP sync status",
)
