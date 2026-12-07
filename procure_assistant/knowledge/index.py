"""The knowledge index: a searchable snapshot of platform records across all projects.

It answers what live, per-project reads cannot: "which projects…", "find the package
with vendor…", "how many projects are in the BOQ stage". It is a snapshot, refreshed
by the poller in `sync.py`; every result carries the time it was indexed, and figures
that matter should still be confirmed with a live read.

Documents carry a `scope`. Only records that any user of the corresponding agent can
already read in the platform are indexed, so the index never widens anyone's access.

Search is keyword-based (SQLite FTS5). When an embedder is configured it becomes
hybrid: keyword and meaning-based results are fused, so "flooring supplier" also finds
a package described as "carpet tile vendor". The scope filter is applied to both.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import aiosqlite

from ..cache import TTLCache, cache_key

logger = logging.getLogger(__name__)

_EMBED_BATCH = 64
_EMBED_CHARS = 4000
_RRF_K = 60
_CANDIDATES = 30

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kb_projects (
    project_id      TEXT PRIMARY KEY,
    name            TEXT NOT NULL DEFAULT '',
    stage           TEXT NOT NULL DEFAULT '',
    fingerprint     TEXT NOT NULL DEFAULT '',
    dirty           INTEGER NOT NULL DEFAULT 1,
    last_synced_at  REAL,
    last_error      TEXT
);
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id        TEXT PRIMARY KEY,
    project_id    TEXT NOT NULL,
    kind          TEXT NOT NULL,
    scope         TEXT NOT NULL,
    title         TEXT NOT NULL,
    body          TEXT NOT NULL,
    facts         TEXT NOT NULL DEFAULT '{}',
    content_hash  TEXT NOT NULL,
    indexed_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_kb_documents_project ON kb_documents (project_id);
CREATE INDEX IF NOT EXISTS idx_kb_documents_kind ON kb_documents (kind, scope);
CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(
    title, body, doc_id UNINDEXED, tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TABLE IF NOT EXISTS kb_state (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS kb_vectors (
    doc_id        TEXT PRIMARY KEY,
    model         TEXT NOT NULL,
    dims          INTEGER NOT NULL,
    content_hash  TEXT NOT NULL,
    vector        BLOB NOT NULL
);
"""

_WORD = re.compile(r"[\w][\w\-./]*", re.UNICODE)


@dataclass(frozen=True)
class Document:
    doc_id: str
    project_id: str
    kind: str          # project | boq | package | pr
    scope: str         # shared | procurement
    title: str
    body: str
    facts: dict[str, Any] = field(default_factory=dict)

    @property
    def content_hash(self) -> str:
        payload = json.dumps([self.kind, self.scope, self.title, self.body, self.facts],
                             sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()


def fts_query(text: str, *, any_term: bool = False) -> str | None:
    """Turn free text into a safe FTS5 expression (quoted prefix terms)."""
    words = [w.strip("-./").lower() for w in _WORD.findall(text or "")]
    words = [w for w in dict.fromkeys(words) if len(w) >= 2][:12]
    if not words:
        return None
    joiner = " OR " if any_term else " AND "
    return joiner.join('"' + w.replace('"', "") + '"*' for w in words)


class KnowledgeIndex:
    def __init__(self, path: Path, *, embedder: Any = None, min_similarity: float = 0.25) -> None:
        self._path = path
        self._db: aiosqlite.Connection | None = None
        #: Optional `llm.Embedder`. Without it, search is keyword-only.
        self._embedder = embedder
        self._min_similarity = min_similarity
        self._matrix: tuple[list[str], Any, list[str], list[str]] | None = None
        self._query_vectors: TTLCache = TTLCache(600.0, 500)

    @property
    def semantic(self) -> bool:
        return self._embedder is not None

    async def open(self) -> None:
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA journal_mode = WAL")
        await self._db.executescript(_SCHEMA)
        await self._db.commit()
        from ..store import secure_database_file

        secure_database_file(self._path)

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Knowledge index is not open")
        return self._db

    # ── Project registry (what to refresh, and when) ─────────────────────────
    async def reconcile_projects(self, listed: dict[str, dict[str, str]]) -> dict[str, int]:
        """Record the current platform project list; flag new and changed projects dirty,
        and drop projects (with their documents) that the platform no longer lists."""
        async with self.db.execute("SELECT project_id, fingerprint FROM kb_projects") as cursor:
            known = {row["project_id"]: row["fingerprint"] for row in await cursor.fetchall()}
        added = changed = 0
        for project_id, info in listed.items():
            if project_id not in known:
                added += 1
                await self.db.execute(
                    "INSERT INTO kb_projects (project_id, name, stage, fingerprint, dirty) VALUES (?,?,?,?,1)",
                    (project_id, info["name"], info["stage"], info["fingerprint"]),
                )
            elif known[project_id] != info["fingerprint"]:
                changed += 1
                await self.db.execute(
                    "UPDATE kb_projects SET name = ?, stage = ?, fingerprint = ?, dirty = 1 WHERE project_id = ?",
                    (info["name"], info["stage"], info["fingerprint"], project_id),
                )
        removed = [project_id for project_id in known if project_id not in listed]
        for project_id in removed:
            await self._delete_project(project_id)
        await self.db.commit()
        return {"added": added, "changed": changed, "removed": len(removed)}

    async def _delete_project(self, project_id: str) -> None:
        await self.db.execute(
            "DELETE FROM kb_fts WHERE doc_id IN (SELECT doc_id FROM kb_documents WHERE project_id = ?)",
            (project_id,),
        )
        await self.db.execute(
            "DELETE FROM kb_vectors WHERE doc_id IN (SELECT doc_id FROM kb_documents WHERE project_id = ?)",
            (project_id,),
        )
        await self.db.execute("DELETE FROM kb_documents WHERE project_id = ?", (project_id,))
        await self.db.execute("DELETE FROM kb_projects WHERE project_id = ?", (project_id,))
        self._matrix = None

    async def mark_dirty(self, project_id: str) -> None:
        """Ask for an early refresh, e.g. because a user is working on this project."""
        await self.db.execute("UPDATE kb_projects SET dirty = 1 WHERE project_id = ?", (project_id,))
        await self.db.commit()

    async def due_projects(self, *, limit: int, active_stages: Iterable[str],
                           active_seconds: float, idle_seconds: float,
                           now: float | None = None) -> list[str]:
        """Projects to refresh this cycle: never-synced and flagged first, then the
        most overdue relative to their refresh target."""
        now = now or time.time()
        active = {s.upper() for s in active_stages}
        async with self.db.execute(
            "SELECT project_id, stage, dirty, last_synced_at FROM kb_projects"
        ) as cursor:
            rows = await cursor.fetchall()
        ranked: list[tuple[float, str]] = []
        for row in rows:
            target = active_seconds if (row["stage"] or "").upper() in active else idle_seconds
            if row["last_synced_at"] is None:
                urgency = float("inf")
            else:
                urgency = (now - row["last_synced_at"]) / target
                if row["dirty"]:
                    urgency += 1000.0
            if urgency >= 1.0:
                ranked.append((urgency, row["project_id"]))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        return [project_id for _, project_id in ranked[:limit]]

    async def replace_project_documents(self, project_id: str, documents: list[Document]) -> dict[str, int]:
        """Make the index match `documents` for one project. Unchanged documents are
        left untouched, so their indexed-at time keeps meaning 'last changed'."""
        now = time.time()
        async with self.db.execute(
            "SELECT doc_id, content_hash FROM kb_documents WHERE project_id = ?", (project_id,)
        ) as cursor:
            existing = {row["doc_id"]: row["content_hash"] for row in await cursor.fetchall()}
        written = 0
        for doc in documents:
            if existing.get(doc.doc_id) == doc.content_hash:
                continue
            written += 1
            await self.db.execute("DELETE FROM kb_fts WHERE doc_id = ?", (doc.doc_id,))
            await self.db.execute(
                "INSERT OR REPLACE INTO kb_documents (doc_id, project_id, kind, scope, title, body, facts, "
                "content_hash, indexed_at) VALUES (?,?,?,?,?,?,?,?,?)",
                (doc.doc_id, project_id, doc.kind, doc.scope, doc.title, doc.body,
                 json.dumps(doc.facts, default=str), doc.content_hash, now),
            )
            await self.db.execute(
                "INSERT INTO kb_fts (title, body, doc_id) VALUES (?,?,?)", (doc.title, doc.body, doc.doc_id)
            )
        keep = {doc.doc_id for doc in documents}
        stale = [doc_id for doc_id in existing if doc_id not in keep]
        for doc_id in stale:
            await self.db.execute("DELETE FROM kb_fts WHERE doc_id = ?", (doc_id,))
            await self.db.execute("DELETE FROM kb_vectors WHERE doc_id = ?", (doc_id,))
            await self.db.execute("DELETE FROM kb_documents WHERE doc_id = ?", (doc_id,))
        if written or stale:
            self._matrix = None  # vectors of changed documents are stale until re-embedded
        await self.db.execute(
            "UPDATE kb_projects SET dirty = 0, last_synced_at = ?, last_error = NULL WHERE project_id = ?",
            (now, project_id),
        )
        await self.db.commit()
        return {"written": written, "removed": len(stale), "unchanged": len(documents) - written}

    async def record_failure(self, project_id: str, error: str) -> None:
        # Stamp the attempt so one broken project cannot monopolise every cycle.
        await self.db.execute(
            "UPDATE kb_projects SET last_error = ?, dirty = 0, last_synced_at = ? WHERE project_id = ?",
            (error[:300], time.time(), project_id),
        )
        await self.db.commit()

    # ── State ────────────────────────────────────────────────────────────────
    async def set_state(self, **values: Any) -> None:
        for key, value in values.items():
            await self.db.execute(
                "INSERT INTO kb_state (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, json.dumps(value)),
            )
        await self.db.commit()

    async def status(self) -> dict[str, Any]:
        async with self.db.execute("SELECT key, value FROM kb_state") as cursor:
            state = {row["key"]: json.loads(row["value"]) for row in await cursor.fetchall()}
        async with self.db.execute(
            "SELECT COUNT(*) AS total, SUM(last_synced_at IS NOT NULL) AS synced, "
            "SUM(last_error IS NOT NULL) AS failing, MIN(last_synced_at) AS oldest FROM kb_projects"
        ) as cursor:
            row = await cursor.fetchone()
        async with self.db.execute("SELECT kind, COUNT(*) AS n FROM kb_documents GROUP BY kind") as cursor:
            kinds = {r["kind"]: r["n"] for r in await cursor.fetchall()}
        async with self.db.execute("SELECT COUNT(*) FROM kb_vectors") as cursor:
            vectors = (await cursor.fetchone())[0]
        return {
            "semantic": self.semantic, "vectors": vectors,
            "projects_known": row["total"] or 0, "projects_indexed": row["synced"] or 0,
            "projects_failing": row["failing"] or 0, "oldest_sync_at": row["oldest"],
            "documents": kinds, **state,
        }

    # ── Embeddings (optional) ────────────────────────────────────────────────
    async def embed_pending(self, limit: int) -> int:
        """Embed documents that have no current vector. Returns how many were embedded.

        A provider failure stops the pass quietly: keyword search keeps working and the
        remaining documents are picked up on the next cycle.
        """
        if self._embedder is None:
            return 0
        import numpy as np

        model, dims = self._embedder.model, self._embedder.dimensions
        async with self.db.execute(
            "SELECT d.doc_id, d.title, d.body, d.content_hash FROM kb_documents d "
            "LEFT JOIN kb_vectors v ON v.doc_id = d.doc_id AND v.content_hash = d.content_hash "
            "AND v.model = ? AND v.dims = ? WHERE v.doc_id IS NULL LIMIT ?",
            (model, dims, limit),
        ) as cursor:
            pending = await cursor.fetchall()
        done = 0
        for offset in range(0, len(pending), _EMBED_BATCH):
            batch = pending[offset:offset + _EMBED_BATCH]
            try:
                vectors = await self._embedder.embed(
                    [f"{row['title']}\n{row['body']}"[:_EMBED_CHARS] for row in batch])
            except Exception as exc:
                logger.warning("Embedding paused (%s); %s documents remain", type(exc).__name__,
                               len(pending) - done)
                break
            for row, vector in zip(batch, vectors):
                array = np.asarray(vector, dtype=np.float32)
                norm = float(np.linalg.norm(array))
                if array.shape != (dims,) or norm == 0.0:
                    continue
                await self.db.execute(
                    "INSERT OR REPLACE INTO kb_vectors (doc_id, model, dims, content_hash, vector) VALUES (?,?,?,?,?)",
                    (row["doc_id"], model, dims, row["content_hash"], (array / norm).tobytes()),
                )
                done += 1
            await self.db.commit()
        if done:
            self._matrix = None
        return done

    async def _vectors(self) -> tuple[list[str], Any, list[str], list[str]]:
        """All current vectors as one matrix (rows are unit length), cached until a write."""
        if self._matrix is not None:
            return self._matrix
        import numpy as np

        model, dims = self._embedder.model, self._embedder.dimensions
        async with self.db.execute(
            "SELECT v.doc_id, v.vector, d.scope, d.kind FROM kb_vectors v JOIN kb_documents d "
            "ON d.doc_id = v.doc_id AND d.content_hash = v.content_hash WHERE v.model = ? AND v.dims = ?",
            (model, dims),
        ) as cursor:
            rows = await cursor.fetchall()
        matrix = (np.frombuffer(b"".join(row["vector"] for row in rows), dtype=np.float32).reshape(len(rows), dims)
                  if rows else np.zeros((0, dims), dtype=np.float32))
        self._matrix = ([row["doc_id"] for row in rows], matrix,
                        [row["scope"] for row in rows], [row["kind"] for row in rows])
        return self._matrix

    async def _semantic_ids(self, query: str, scopes: list[str], kind: str | None, limit: int) -> list[str]:
        import numpy as np

        doc_ids, matrix, doc_scopes, doc_kinds = await self._vectors()
        if not doc_ids:
            return []
        key = cache_key(self._embedder.model, self._embedder.dimensions, query.strip().lower())
        vector = self._query_vectors.get(key)
        if vector is None:
            embedded = await self._embedder.embed([query[:_EMBED_CHARS]])
            vector = np.asarray(embedded[0], dtype=np.float32)
            norm = float(np.linalg.norm(vector))
            if vector.shape != (matrix.shape[1],) or norm == 0.0:
                return []
            vector = vector / norm
            self._query_vectors.put(key, vector)
        scores = matrix @ vector
        allowed = set(scopes)
        ranked = sorted(
            (index for index in range(len(doc_ids))
             if doc_scopes[index] in allowed and (kind is None or doc_kinds[index] == kind)
             and scores[index] >= self._min_similarity),
            key=lambda index: -float(scores[index]),
        )
        return [doc_ids[index] for index in ranked[:limit]]

    # ── Search ───────────────────────────────────────────────────────────────
    async def search(self, query: str, *, scopes: Iterable[str], kind: str | None = None,
                     limit: int = 10) -> list[dict[str, Any]]:
        """Best matches for `query` within `scopes`. Each row says how it matched."""
        scopes = list(scopes)
        if not scopes:
            return []
        if self._embedder is None:
            return [{**row, "match": "keyword"} for row in await self._keyword(query, scopes, kind, limit)]

        keyword = await self._keyword(query, scopes, kind, max(limit, _CANDIDATES))
        try:
            semantic_ids = await self._semantic_ids(query, scopes, kind, max(limit, _CANDIDATES))
        except Exception as exc:  # the provider is down: keyword results still stand
            logger.warning("Semantic search unavailable (%s); using keyword results", type(exc).__name__)
            semantic_ids = []

        # Reciprocal rank fusion: a document ranked well by either method scores well,
        # and one ranked well by both scores best.
        fused: dict[str, float] = {}
        how: dict[str, set[str]] = {}
        for rank, row in enumerate(keyword):
            fused[row["doc_id"]] = fused.get(row["doc_id"], 0.0) + 1.0 / (_RRF_K + rank + 1)
            how.setdefault(row["doc_id"], set()).add("keyword")
        for rank, doc_id in enumerate(semantic_ids):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (_RRF_K + rank + 1)
            how.setdefault(doc_id, set()).add("semantic")
        top = sorted(fused, key=lambda doc_id: -fused[doc_id])[:limit]

        rows = {row["doc_id"]: row for row in keyword}
        missing = [doc_id for doc_id in top if doc_id not in rows]
        if missing:
            rows.update({row["doc_id"]: row for row in await self._by_ids(missing, scopes)})
        return [{**rows[doc_id], "match": "both" if len(how[doc_id]) == 2 else next(iter(how[doc_id]))}
                for doc_id in top if doc_id in rows]

    async def _by_ids(self, doc_ids: list[str], scopes: list[str]) -> list[dict[str, Any]]:
        id_marks, scope_marks = ",".join("?" for _ in doc_ids), ",".join("?" for _ in scopes)
        async with self.db.execute(
            "SELECT d.doc_id, d.project_id, d.kind, d.title, d.body, d.facts, d.indexed_at, "
            "p.name AS project_name FROM kb_documents d LEFT JOIN kb_projects p ON p.project_id = d.project_id "
            f"WHERE d.doc_id IN ({id_marks}) AND d.scope IN ({scope_marks})",
            [*doc_ids, *scopes],
        ) as cursor:
            return [self._row(row) for row in await cursor.fetchall()]

    async def _keyword(self, query: str, scopes: list[str], kind: str | None,
                       limit: int) -> list[dict[str, Any]]:
        marks = ",".join("?" for _ in scopes)
        for any_term in (False, True):  # all terms first; relax to any term if nothing matches
            expression = fts_query(query, any_term=any_term)
            if expression is None:
                return []
            sql = (
                "SELECT d.doc_id, d.project_id, d.kind, d.title, d.body, d.facts, d.indexed_at, "
                "p.name AS project_name FROM kb_fts f JOIN kb_documents d ON d.doc_id = f.doc_id "
                "LEFT JOIN kb_projects p ON p.project_id = d.project_id "
                f"WHERE kb_fts MATCH ? AND d.scope IN ({marks})"
            )
            params: list[Any] = [expression, *scopes]
            if kind:
                sql += " AND d.kind = ?"
                params.append(kind)
            sql += " ORDER BY bm25(kb_fts, 4.0, 1.0) LIMIT ?"
            params.append(limit)
            async with self.db.execute(sql, params) as cursor:
                rows = await cursor.fetchall()
            if rows:
                return [self._row(row) for row in rows]
        return []

    async def documents(self, *, kind: str, scopes: Iterable[str]) -> list[dict[str, Any]]:
        scopes = list(scopes)
        marks = ",".join("?" for _ in scopes)
        async with self.db.execute(
            "SELECT d.doc_id, d.project_id, d.kind, d.title, d.body, d.facts, d.indexed_at, "
            "p.name AS project_name FROM kb_documents d LEFT JOIN kb_projects p ON p.project_id = d.project_id "
            f"WHERE d.kind = ? AND d.scope IN ({marks})",
            [kind, *scopes],
        ) as cursor:
            return [self._row(row) for row in await cursor.fetchall()]

    @staticmethod
    def _row(row: aiosqlite.Row) -> dict[str, Any]:
        return {
            "doc_id": row["doc_id"], "project_id": row["project_id"],
            "project_name": row["project_name"], "kind": row["kind"], "title": row["title"],
            "body": row["body"], "facts": json.loads(row["facts"] or "{}"),
            "indexed_at": row["indexed_at"],
        }
