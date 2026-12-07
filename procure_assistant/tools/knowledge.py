"""Cross-project tools backed by the synced knowledge index.

These answer questions that span projects. Results are a snapshot: each carries the
time it was indexed, and the agent is told to confirm important figures live.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field

from ..gateway import GatewayError
from .base import ToolContext, ToolOutput, ToolSpec, count_by, number

_SNAPSHOT_NOTE = (
    "These results come from the synced index, not a live read. State the 'as of' time "
    "when quoting them, and confirm any figure that matters with a live project tool."
)


def _iso(timestamp: float | None) -> str | None:
    if not timestamp:
        return None
    return datetime.fromtimestamp(timestamp, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _index(ctx: ToolContext):
    if ctx.knowledge is None:
        raise GatewayError(
            "Cross-project search is not available: knowledge sync is not enabled on this "
            "server. Questions about one named project still work."
        )
    return ctx.knowledge


def _as_of(rows: list[dict[str, Any]]) -> dict[str, Any]:
    stamps = [r["indexed_at"] for r in rows if r.get("indexed_at")]
    if not stamps:
        return {"note": _SNAPSHOT_NOTE}
    return {"oldest_record_as_of": _iso(min(stamps)), "newest_record_as_of": _iso(max(stamps)),
            "note": _SNAPSHOT_NOTE}


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(min_length=2, max_length=120,
                       description="Words to look for: a vendor, package name, location, SAP number, category…")
    kind: Literal["project", "boq", "package", "pr"] | None = Field(
        default=None, description="Optional. Limit results to one kind of record.")
    limit: int = Field(default=8, ge=1, le=15)


class FindProjectsArgs(BaseModel):
    stage: str | None = Field(default=None, max_length=30,
                              description="Project stage, e.g. ESTIMATION, BOQ, PACKAGE, PR, COMPLETED.")
    status: str | None = Field(default=None, max_length=30, description="Project status.")
    location: str | None = Field(default=None, max_length=60, description="City or location (partial match).")
    studio: str | None = Field(default=None, max_length=60, description="Studio (partial match).")
    name_contains: str | None = Field(default=None, max_length=60)
    min_gsv: float | None = Field(default=None, ge=0)
    max_gsv: float | None = Field(default=None, ge=0)
    sort_by: Literal["gsv", "name", "carpet_area"] = "gsv"
    limit: int = Field(default=20, ge=1, le=50)


def _matches(value: Any, wanted: str | None, *, exact: bool = False) -> bool:
    if not wanted:
        return True
    text, needle = str(value or "").strip().lower(), wanted.strip().lower()
    return text == needle if exact else needle in text


def make_knowledge_tools(scopes: tuple[str, ...]) -> tuple[ToolSpec, ToolSpec]:
    """Build the two index tools for an agent that may read `scopes`."""
    kinds = "projects" if scopes == ("shared",) else "projects, BOQs, packages and PRs"

    async def search_knowledge(ctx: ToolContext, args: SearchKnowledgeArgs) -> ToolOutput:
        rows = await _index(ctx).search(args.query, scopes=scopes, kind=args.kind, limit=args.limit)
        data = [{"kind": r["kind"], "title": r["title"], "project_id": r["project_id"],
                 "project_name": r["project_name"], "summary": r["body"], "facts": r["facts"],
                 "as_of": _iso(r["indexed_at"]), "match": r.get("match", "keyword")} for r in rows]
        return ToolOutput(data=data, source=f"Knowledge index: “{args.query}”",
                          computed={"matches": len(data), "by_kind": count_by(data, "kind"), **_as_of(rows)})

    async def find_projects(ctx: ToolContext, args: FindProjectsArgs) -> ToolOutput:
        cards = await _index(ctx).documents(kind="project", scopes=scopes)
        selected = []
        for card in cards:
            facts = card["facts"]
            gsv = number(facts.get("projectGSV"))
            if not (_matches(facts.get("stage"), args.stage, exact=True)
                    and _matches(facts.get("status"), args.status, exact=True)
                    and _matches(facts.get("location"), args.location)
                    and _matches(facts.get("projectStudio"), args.studio)
                    and _matches(facts.get("name"), args.name_contains)):
                continue
            if args.min_gsv is not None and (gsv is None or gsv < args.min_gsv):
                continue
            if args.max_gsv is not None and (gsv is None or gsv > args.max_gsv):
                continue
            selected.append({**facts, "as_of": _iso(card["indexed_at"]), "_at": card["indexed_at"]})

        sort_key = {"gsv": lambda r: -(number(r.get("projectGSV")) or 0.0),
                    "carpet_area": lambda r: -(number(r.get("carpetArea")) or 0.0),
                    "name": lambda r: str(r.get("name") or "").lower()}[args.sort_by]
        selected.sort(key=sort_key)

        # Totals are per currency: amounts in different currencies are never added.
        gsv_by_currency: dict[str, float] = {}
        for row in selected:
            amount = number(row.get("projectGSV"))
            if amount is not None:
                key = str(row.get("currencyCode") or "UNSPECIFIED")
                gsv_by_currency[key] = round(gsv_by_currency.get(key, 0.0) + amount, 2)
        computed = {
            "projects_matching": len(selected), "projects_in_index": len(cards),
            "by_stage": count_by(selected, "stage"), "by_status": count_by(selected, "status"),
            "by_location": dict(list(count_by(selected, "location").items())[:15]),
            "total_gsv_by_currency": gsv_by_currency,
            **_as_of([{"indexed_at": r["_at"]} for r in selected]),
        }
        shown = [{k: v for k, v in row.items() if k != "_at"} for row in selected[: args.limit]]
        computed["records_shown"] = len(shown)
        return ToolOutput(data=shown, source="Knowledge index: project filter", computed=computed)

    return (
        ToolSpec(
            name="search_knowledge",
            description=(
                f"Search across ALL projects in the synced index ({kinds}). Use for "
                "questions that are not about one known project, e.g. 'which projects use "
                "vendor X', 'find the PR with SAP PO 4500001'. Returns a snapshot with an "
                "as-of time, not live data."
            ),
            args_model=SearchKnowledgeArgs, handler=search_knowledge,
            activity="Searching across projects",
        ),
        ToolSpec(
            name="find_projects",
            description=(
                "Filter and count projects across the whole portfolio by stage, status, "
                "location, studio or GSV range, with counts by stage and location and GSV "
                "totals per currency computed in code. Snapshot with an as-of time."
            ),
            args_model=FindProjectsArgs, handler=find_projects,
            activity="Filtering the project portfolio",
        ),
    )
