"""Scheduled polling that keeps the knowledge index current.

The platform emits no change events for BOQ, package or PR records, so the index is refreshed
by re-reading the platform on a schedule, through the same read-only, allow-listed paths the
agents use, authenticated as a registered platform machine client.

Each cycle:
  1. List every non-archived project (cheap, paged). New projects and projects whose
     listing row changed are flagged; projects the platform no longer lists are removed.
  2. Refresh a bounded number of projects: flagged ones first, then the most overdue.
     Projects in an active stage are refreshed far more often than idle ones.

A project a user is working on in the assistant is flagged as soon as a live lookup
touches it, so it is refreshed on the next cycle.

The index therefore lags the platform by up to a refresh interval. It is a search aid; live
tool reads remain the source of truth for figures.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
from typing import Any

from ..config import Settings
from ..gateway import GatewayClient, GatewayError, SessionCredentials
from ..tools.base import ToolContext, number, pick, rows_of, total_of
from ..tools.common import P, sub_category_names
from .index import Document, KnowledgeIndex

logger = logging.getLogger(__name__)

_STAGES_WITH_BOQ = {"BOQ", "PACKAGE", "PR", "COMPLETED"}
_LIST_FIELDS = ("id", "name", "location", "projectStudio", "country", "currencyCode",
                "estimationType", "stage", "status", "carpetArea", "wbsCode",
                "publishedEstimationRevisionId", "projectGSV",
                "projectCOGS", "projectNSV")


class ServiceAuthError(Exception):
    """The indexer could not obtain a machine-client token."""


class ServiceTokenProvider:
    """OAuth client-credentials token for the indexer, cached until shortly before expiry."""

    def __init__(self, settings: Settings, gateway: GatewayClient, clock=time.monotonic) -> None:
        self._settings = settings
        self._gateway = gateway
        self._clock = clock
        self._token: str | None = None
        self._expires_at = 0.0

    def invalidate(self) -> None:
        self._token = None

    async def credentials(self) -> SessionCredentials:
        if self._token and self._clock() < self._expires_at:
            return SessionCredentials("", bearer_token=self._token)
        s = self._settings
        if not s.platform_client_id or not s.platform_client_secret:
            raise ServiceAuthError("Platform machine client is not configured")
        basic = base64.b64encode(
            f"{s.platform_client_id}:{s.platform_client_secret.get_secret_value()}".encode()
        ).decode()
        try:
            response = await self._gateway.raw(
                "POST", "/api/authentication/client/token", SessionCredentials(""),
                content=b"grant_type=client_credentials",
                headers={"Authorization": f"Basic {basic}",
                         "Content-Type": "application/x-www-form-urlencoded"},
            )
        except GatewayError as exc:
            raise ServiceAuthError(exc.user_message) from exc
        if response.status_code != 200:
            raise ServiceAuthError(f"token request refused (HTTP {response.status_code})")
        body = response.json()
        token = body.get("access_token")
        if not isinstance(token, str) or not token:
            raise ServiceAuthError("token response carried no access token")
        lifetime = float(body.get("expires_in") or 300)
        self._token = token
        self._expires_at = self._clock() + max(30.0, lifetime - 60.0)
        return SessionCredentials("", bearer_token=token)


def fingerprint(row: dict[str, Any]) -> str:
    """Changes whenever anything the project listing shows about a project changes."""
    basis = "|".join(str(row.get(key, "")) for key in _LIST_FIELDS)
    return hashlib.sha256(basis.encode()).hexdigest()[:24]


def _money(value: Any, currency: str | None) -> str:
    amount = number(value)
    if amount is None:
        return ""
    return f"{currency + ' ' if currency else ''}{amount:,.2f}"


def _sentence(parts: list[tuple[str, Any]]) -> str:
    return ". ".join(f"{label} {value}" for label, value in parts if value not in (None, "", [], {})) + "."


class ProjectDocumentBuilder:
    """Reads one project from the platform and renders its index documents.

    Only endpoints with no per-user visibility rule are read here (project, BOQ,
    packages and PRs). Estimation revisions and sourcing events are visible in the platform
    only to their owners, collaborators and heads, so they are never indexed.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def _get(self, ctx: ToolContext, path: str, **params: Any) -> Any:
        if self._settings.kb_request_delay_ms:
            await asyncio.sleep(self._settings.kb_request_delay_ms / 1000)
        return await ctx.get(path, **params)

    async def build(self, ctx: ToolContext, listing: dict[str, Any]) -> list[Document]:
        project_id = str(listing["id"])
        documents = [await self._project_card(ctx, listing)]
        if str(listing.get("stage") or "").upper() in _STAGES_WITH_BOQ:
            boq = await self._boq(ctx, project_id, listing)
            if boq:
                documents.append(boq)
            documents.extend(await self._packages(ctx, project_id, listing))
        return documents

    async def _project_card(self, ctx: ToolContext, listing: dict[str, Any]) -> Document:
        project_id = str(listing["id"])
        details: dict[str, Any] = {}
        try:
            record = await self._get(ctx, f"{P}/project/project-with-details/{project_id}")
            if isinstance(record, dict) and isinstance(record.get("projectDetails"), dict):
                details = record["projectDetails"]
        except GatewayError:
            pass  # a project without details is still worth indexing from its listing row
        currency = listing.get("currencyCode")
        facts = pick(listing, *_LIST_FIELDS)
        facts.update(pick(details, "totalHeadCount", "builtUpArea", "totalFloors", "workingType"))
        name = str(listing.get("name") or project_id)
        body = _sentence([
            ("Project", name), ("Location", listing.get("location")),
            ("Country", listing.get("country")), ("Studio", listing.get("projectStudio")),
            ("Stage", listing.get("stage")), ("Status", listing.get("status")),
            ("Estimation type", listing.get("estimationType")),
            ("Carpet area", listing.get("carpetArea")), ("Built-up area", details.get("builtUpArea")),
            ("Floors", details.get("totalFloors")), ("Headcount", details.get("totalHeadCount")),
            ("Working type", details.get("workingType")), ("WBS code", listing.get("wbsCode")),
            ("GSV", _money(listing.get("projectGSV"), currency)),
            ("COGS", _money(listing.get("projectCOGS"), currency)),
            ("NSV", _money(listing.get("projectNSV"), currency)),
        ])
        return Document(f"project:{project_id}", project_id, "project", "shared", name, body, facts)

    async def _boq(self, ctx: ToolContext, project_id: str, listing: dict[str, Any]) -> Document | None:
        try:
            summary = await self._get(ctx, f"{P}/boq/get-by-project/{project_id}/summary")
        except GatewayError:
            return None
        if not isinstance(summary, dict) or not summary.get("id"):
            return None
        names = await sub_category_names(ctx)
        categories = [names.get(str(s), str(s)) for s in summary.get("subCategoryIds") or []]
        facts: dict[str, Any] = {**pick(summary, "status", "revisionNumber", "floorTracked"),
                                 "currencyCode": listing.get("currencyCode"), "categories": categories}
        try:
            aggregates = rows_of(await self._get(ctx, f"{P}/boq/item-aggregates/{project_id}", boqId=summary["id"]))
            facts.update(items=len(aggregates), totalAmount=total_of(aggregates, "totalAmount"),
                         remainingAmount=total_of(aggregates, "remainingAmount"),
                         cogsAmount=total_of(aggregates, "cogsAmount"))
        except GatewayError:
            pass
        currency = listing.get("currencyCode")
        name = str(listing.get("name") or project_id)
        body = _sentence([
            ("BOQ for project", name), ("Status", facts.get("status")),
            ("Revision", facts.get("revisionNumber")), ("Items", facts.get("items")),
            ("Total amount", _money(facts.get("totalAmount"), currency)),
            ("Remaining un-packaged amount", _money(facts.get("remainingAmount"), currency)),
            ("COGS", _money(facts.get("cogsAmount"), currency)),
            ("Categories", ", ".join(categories)),
        ])
        return Document(f"boq:{project_id}", project_id, "boq", "procurement", f"BOQ: {name}", body, facts)

    async def _packages(self, ctx: ToolContext, project_id: str, listing: dict[str, Any]) -> list[Document]:
        documents: list[Document] = []
        currency = listing.get("currencyCode")
        name = str(listing.get("name") or project_id)
        budget = self._settings.kb_max_packages_per_project
        for kind, path in (("package", f"{P}/package/list/{project_id}"), ("pr", f"{P}/package/get-pr/{project_id}")):
            page = 0
            while len(documents) < budget:
                try:
                    payload = await self._get(ctx, path, pageNo=page, pageSize=50)
                except GatewayError:
                    break
                rows = rows_of(payload)
                for row in rows:
                    if not isinstance(row, dict) or not row.get("id"):
                        continue
                    vendor = row.get("vendor")
                    vendor_name = vendor.get("name") if isinstance(vendor, dict) else vendor
                    facts = {**pick(row, "id", "name", "status", "prType", "total", "totalCogs",
                                    "totalNsv", "sapPurchaseRequest", "sapPONumber"),
                             "vendor": vendor_name, "currencyCode": currency}
                    label = "Purchase requisition" if kind == "pr" else "Package"
                    body = _sentence([
                        (label, row.get("name")), ("Project", name), ("Status", row.get("status")),
                        ("Type", row.get("prType")), ("Vendor", vendor_name),
                        ("Total", _money(row.get("total"), currency)),
                        ("COGS", _money(row.get("totalCogs"), currency)),
                        ("SAP purchase requisition", row.get("sapPurchaseRequest")),
                        ("SAP PO number", row.get("sapPONumber")),
                    ])
                    documents.append(Document(
                        f"{kind}:{row['id']}", project_id, kind, "procurement",
                        f"{label}: {row.get('name') or row['id']} ({name})", body,
                        {k: v for k, v in facts.items() if v not in (None, "")},
                    ))
                if not isinstance(payload, dict) or payload.get("last", True) or not rows:
                    break
                page += 1
        return documents[:budget]


class KnowledgeSync:
    def __init__(self, settings: Settings, gateway: GatewayClient, index: KnowledgeIndex,
                 tokens: ServiceTokenProvider | None = None, guard: Any = None) -> None:
        self._settings = settings
        #: `guardrails.Guardrails`: record text is scrubbed before it is stored, so the
        #: index (and the embedding provider) never holds what the agents may not see.
        self._guard = guard
        self._gateway = gateway
        self._index = index
        self._tokens = tokens or ServiceTokenProvider(settings, gateway)
        self._builder = ProjectDocumentBuilder(settings)
        self._task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._loop(), name="knowledge-sync")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None

    async def _loop(self) -> None:
        await asyncio.sleep(2)  # let start-up finish before the first cycle
        while True:
            try:
                await self.run_cycle()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Knowledge sync cycle failed")
            await asyncio.sleep(self._settings.kb_sync_interval_seconds)

    async def _list_projects(self, ctx: ToolContext) -> dict[str, dict[str, Any]]:
        listed: dict[str, dict[str, Any]] = {}
        page = 0
        while len(listed) < self._settings.kb_max_projects:
            payload = await ctx.get(f"{P}/project/list", searchQuery="", pageNo=page, pageSize=100,
                                    sort="DESC", sortByColumn="id")
            rows = rows_of(payload)
            for row in rows:
                if isinstance(row, dict) and row.get("id"):
                    listed[str(row["id"])] = row
            if not isinstance(payload, dict) or payload.get("last", True) or not rows:
                break
            page += 1
            if self._settings.kb_request_delay_ms:
                await asyncio.sleep(self._settings.kb_request_delay_ms / 1000)
        return listed

    def _scrub(self, doc: Document) -> Document:
        if self._guard is None:
            return doc
        facts = self._guard.scrub(doc.facts).value
        return Document(doc.doc_id, doc.project_id, doc.kind, doc.scope,
                        self._guard.scrub_text(doc.title), self._guard.scrub_text(doc.body),
                        facts if isinstance(facts, dict) else {})

    async def run_cycle(self) -> dict[str, Any]:
        """One polling cycle. Safe to call directly (tests, manual refresh)."""
        async with self._lock:
            started = time.time()
            s = self._settings
            try:
                creds = await self._tokens.credentials()
            except ServiceAuthError as exc:
                logger.warning("Knowledge sync skipped: %s", exc)
                await self._index.set_state(last_cycle_at=started, last_cycle_status="auth_failed")
                return {"status": "auth_failed"}
            ctx = ToolContext(self._gateway, creds, s)

            try:
                listed = await self._list_projects(ctx)
            except GatewayError as exc:
                if exc.status in (401, 403):
                    self._tokens.invalidate()
                logger.warning("Knowledge sync could not list projects: %s", exc.user_message)
                await self._index.set_state(last_cycle_at=started, last_cycle_status="list_failed")
                return {"status": "list_failed"}

            changes = await self._index.reconcile_projects({
                project_id: {"name": str(row.get("name") or ""), "stage": str(row.get("stage") or ""),
                             "fingerprint": fingerprint(row)}
                for project_id, row in listed.items()
            })
            due = await self._index.due_projects(
                limit=s.kb_max_projects_per_cycle, active_stages=s.kb_active_stages,
                active_seconds=s.kb_active_refresh_minutes * 60, idle_seconds=s.kb_idle_refresh_hours * 3600,
            )
            refreshed = failed = written = 0
            for project_id in due:
                row = listed.get(project_id)
                if row is None:
                    continue
                try:
                    documents = [self._scrub(doc) for doc in await self._builder.build(ctx, row)]
                    result = await self._index.replace_project_documents(project_id, documents)
                    refreshed += 1
                    written += result["written"]
                except GatewayError as exc:
                    failed += 1
                    await self._index.record_failure(project_id, exc.user_message)
                    if exc.status == 401:
                        self._tokens.invalidate()
                        break
                except Exception:
                    failed += 1
                    logger.exception("Indexing project %s failed", project_id)
                    await self._index.record_failure(project_id, "unexpected indexing error")
            embedded = await self._index.embed_pending(s.kb_embed_max_docs_per_cycle)
            summary = {"status": "ok", "listed": len(listed), **changes, "refreshed": refreshed,
                       "failed": failed, "documents_written": written, "embedded": embedded,
                       "seconds": round(time.time() - started, 2)}
            await self._index.set_state(last_cycle_at=started, last_cycle_status="ok", last_cycle=summary)
            logger.info("knowledge sync %s", summary)
            return summary


__all__ = ["KnowledgeSync", "ProjectDocumentBuilder", "ServiceTokenProvider", "ServiceAuthError",
           "fingerprint"]
