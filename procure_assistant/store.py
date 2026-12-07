"""Conversation history, usage accounting, traces and feedback (SQLite).

Every conversation row is owned by a platform user id and every query filters on it, so one
user can never read another user's conversations. No credentials are stored here.

Traces hold timings, outcomes and token counts only (never prompt, answer or record
text), which is why the admin metrics endpoints may aggregate them across users.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite

from .telemetry import percentile

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversations (
    id          TEXT PRIMARY KEY,
    user_id     TEXT NOT NULL,
    title       TEXT NOT NULL,
    context     TEXT NOT NULL DEFAULT '{}',
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_conversations_user ON conversations (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id              TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL REFERENCES conversations (id) ON DELETE CASCADE,
    role            TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content         TEXT NOT NULL,
    meta            TEXT NOT NULL DEFAULT '{}',
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_conversation ON messages (conversation_id, created_at);

CREATE TABLE IF NOT EXISTS usage (
    id                TEXT PRIMARY KEY,
    user_id           TEXT NOT NULL,
    conversation_id   TEXT,
    day               TEXT NOT NULL,
    model             TEXT NOT NULL,
    agents            TEXT NOT NULL,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    llm_calls         INTEGER NOT NULL DEFAULT 0,
    tool_calls        INTEGER NOT NULL DEFAULT 0,
    duration_ms       INTEGER NOT NULL DEFAULT 0,
    status            TEXT NOT NULL,
    created_at        REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_usage_user_day ON usage (user_id, day);

CREATE TABLE IF NOT EXISTS traces (
    trace_id        TEXT PRIMARY KEY,
    user_id         TEXT NOT NULL,
    conversation_id TEXT,
    message_id      TEXT,
    day             TEXT NOT NULL,
    status          TEXT NOT NULL,
    code            TEXT,
    agents          TEXT NOT NULL DEFAULT '',
    duration_ms     INTEGER NOT NULL DEFAULT 0,
    input_tokens    INTEGER NOT NULL DEFAULT 0,
    output_tokens   INTEGER NOT NULL DEFAULT 0,
    cached_tokens   INTEGER NOT NULL DEFAULT 0,
    llm_calls       INTEGER NOT NULL DEFAULT 0,
    tool_calls      INTEGER NOT NULL DEFAULT 0,
    spans           TEXT NOT NULL DEFAULT '[]',
    guardrails      TEXT NOT NULL DEFAULT '{}',
    prompt_version  TEXT,
    created_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_traces_created ON traces (created_at DESC);

CREATE TABLE IF NOT EXISTS feedback (
    message_id      TEXT PRIMARY KEY REFERENCES messages (id) ON DELETE CASCADE,
    user_id         TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    trace_id        TEXT,
    rating          TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment         TEXT NOT NULL DEFAULT '',
    created_at      REAL NOT NULL,
    updated_at      REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_updated ON feedback (updated_at DESC);
"""

_MAX_METRIC_ROWS = 20_000


def secure_database_file(path: Path) -> None:
    """Restrict the database (and its WAL files) to the service account."""
    if str(path) == ":memory:":
        return
    try:
        os.chmod(path.parent, 0o700)
        for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            if candidate.exists():
                os.chmod(candidate, 0o600)
    except OSError:
        pass  # not fatal: some filesystems (and Windows) do not support modes


def utc_day(ts: float | None = None) -> str:
    return datetime.fromtimestamp(ts or time.time(), tz=timezone.utc).strftime("%Y-%m-%d")


def make_title(prompt: str, limit: int = 60) -> str:
    text = " ".join(prompt.split())
    if len(text) <= limit:
        return text or "New conversation"
    return text[:limit].rsplit(" ", 1)[0].rstrip(",.;:") + "…"


class Store:
    def __init__(self, path: Path) -> None:
        self._path = path
        self._db: aiosqlite.Connection | None = None

    async def open(self) -> None:
        if str(self._path) != ":memory:":
            self._path.parent.mkdir(parents=True, exist_ok=True)
        self._db = await aiosqlite.connect(self._path)
        self._db.row_factory = aiosqlite.Row
        await self._db.execute("PRAGMA foreign_keys = ON")
        await self._db.execute("PRAGMA journal_mode = WAL")
        await self._db.executescript(_SCHEMA)
        await self._migrate()
        await self._db.commit()
        secure_database_file(self._path)

    async def _migrate(self) -> None:
        """Additive changes to tables created by an earlier version."""
        async with self._db.execute("PRAGMA table_info(usage)") as cursor:
            columns = {row["name"] for row in await cursor.fetchall()}
        if "cached_tokens" not in columns:
            await self._db.execute("ALTER TABLE usage ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0")

    async def close(self) -> None:
        if self._db is not None:
            await self._db.close()
            self._db = None

    @property
    def db(self) -> aiosqlite.Connection:
        if self._db is None:
            raise RuntimeError("Store is not open")
        return self._db

    # ── Conversations ────────────────────────────────────────────────────────
    async def create_conversation(self, user_id: str, title: str) -> dict[str, Any]:
        now = time.time()
        conversation_id = uuid.uuid4().hex
        await self.db.execute(
            "INSERT INTO conversations (id, user_id, title, created_at, updated_at) VALUES (?,?,?,?,?)",
            (conversation_id, user_id, title, now, now),
        )
        await self.db.commit()
        return {"id": conversation_id, "title": title, "created_at": now, "updated_at": now}

    async def count_conversations(self, user_id: str) -> int:
        async with self.db.execute(
            "SELECT COUNT(*) FROM conversations WHERE user_id = ?", (user_id,)
        ) as cursor:
            return (await cursor.fetchone())[0]

    async def list_conversations(self, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        async with self.db.execute(
            "SELECT id, title, created_at, updated_at FROM conversations "
            "WHERE user_id = ? ORDER BY updated_at DESC LIMIT ?",
            (user_id, limit),
        ) as cursor:
            return [dict(row) for row in await cursor.fetchall()]

    async def get_conversation(self, user_id: str, conversation_id: str) -> dict[str, Any] | None:
        async with self.db.execute(
            "SELECT id, title, context, created_at, updated_at FROM conversations "
            "WHERE id = ? AND user_id = ?",
            (conversation_id, user_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return None
        data = dict(row)
        data["context"] = json.loads(data["context"] or "{}")
        return data

    async def rename_conversation(self, user_id: str, conversation_id: str, title: str) -> bool:
        cursor = await self.db.execute(
            "UPDATE conversations SET title = ? WHERE id = ? AND user_id = ?",
            (title, conversation_id, user_id),
        )
        await self.db.commit()
        return cursor.rowcount > 0

    async def delete_conversation(self, user_id: str, conversation_id: str) -> bool:
        cursor = await self.db.execute(
            "DELETE FROM conversations WHERE id = ? AND user_id = ?", (conversation_id, user_id)
        )
        await self.db.commit()
        return cursor.rowcount > 0

    async def set_context(self, user_id: str, conversation_id: str, context: dict[str, Any]) -> None:
        await self.db.execute(
            "UPDATE conversations SET context = ? WHERE id = ? AND user_id = ?",
            (json.dumps(context), conversation_id, user_id),
        )
        await self.db.commit()

    async def purge_expired(self, retention_days: int, trace_retention_days: int | None = None) -> int:
        cutoff = time.time() - retention_days * 86400
        cursor = await self.db.execute("DELETE FROM conversations WHERE updated_at < ?", (cutoff,))
        await self.db.execute("DELETE FROM usage WHERE created_at < ?", (cutoff,))
        trace_cutoff = time.time() - (trace_retention_days or retention_days) * 86400
        await self.db.execute("DELETE FROM traces WHERE created_at < ?", (trace_cutoff,))
        await self.db.commit()
        return cursor.rowcount

    # ── Messages ─────────────────────────────────────────────────────────────
    async def add_message(
        self, conversation_id: str, role: str, content: str, meta: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        now = time.time()
        message_id = uuid.uuid4().hex
        await self.db.execute(
            "INSERT INTO messages (id, conversation_id, role, content, meta, created_at) VALUES (?,?,?,?,?,?)",
            (message_id, conversation_id, role, content, json.dumps(meta or {}), now),
        )
        await self.db.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?", (now, conversation_id)
        )
        await self.db.commit()
        return {"id": message_id, "role": role, "content": content, "meta": meta or {}, "created_at": now}

    async def list_messages(self, conversation_id: str, last: int | None = None) -> list[dict[str, Any]]:
        """Messages in order. `last` returns only the most recent N."""
        sql = ("SELECT m.id, m.role, m.content, m.meta, m.created_at, f.rating AS feedback "
               "FROM messages m LEFT JOIN feedback f ON f.message_id = m.id WHERE m.conversation_id = ? ")
        params: list[Any] = [conversation_id]
        if last is None:
            sql += "ORDER BY m.created_at, m.rowid"
        else:
            sql += "ORDER BY m.created_at DESC, m.rowid DESC LIMIT ?"
            params.append(max(0, last))
        async with self.db.execute(sql, params) as cursor:
            rows = [dict(row) for row in await cursor.fetchall()]
        if last is not None:
            rows.reverse()
        for row in rows:
            row["meta"] = json.loads(row["meta"] or "{}")
        return rows

    async def delete_message(self, message_id: str) -> None:
        await self.db.execute("DELETE FROM messages WHERE id = ?", (message_id,))
        await self.db.commit()

    # ── Usage ────────────────────────────────────────────────────────────────
    async def record_usage(
        self, *, user_id: str, conversation_id: str | None, model: str, agents: list[str],
        input_tokens: int, output_tokens: int, llm_calls: int, tool_calls: int,
        duration_ms: int, status: str, cached_tokens: int = 0,
    ) -> None:
        now = time.time()
        await self.db.execute(
            "INSERT INTO usage (id, user_id, conversation_id, day, model, agents, input_tokens, "
            "output_tokens, llm_calls, tool_calls, duration_ms, status, created_at, cached_tokens) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (uuid.uuid4().hex, user_id, conversation_id, utc_day(now), model, ",".join(agents),
             input_tokens, output_tokens, llm_calls, tool_calls, duration_ms, status, now, cached_tokens),
        )
        await self.db.commit()

    async def usage_today(self, user_id: str) -> dict[str, int]:
        async with self.db.execute(
            "SELECT COALESCE(SUM(input_tokens + output_tokens), 0), COUNT(*) FROM usage "
            "WHERE user_id = ? AND day = ?",
            (user_id, utc_day()),
        ) as cursor:
            tokens, turns = await cursor.fetchone()
        return {"tokens": int(tokens), "turns": int(turns)}

    # ── Traces ───────────────────────────────────────────────────────────────
    async def record_trace(
        self, *, trace_id: str, user_id: str, conversation_id: str | None, message_id: str | None,
        status: str, code: str | None, agents: list[str], duration_ms: int, input_tokens: int = 0,
        output_tokens: int = 0, cached_tokens: int = 0, llm_calls: int = 0, tool_calls: int = 0,
        spans_json: str = "[]", guardrails: dict[str, int] | None = None, prompt_version: str | None = None,
    ) -> None:
        now = time.time()
        await self.db.execute(
            "INSERT OR REPLACE INTO traces (trace_id, user_id, conversation_id, message_id, day, status, "
            "code, agents, duration_ms, input_tokens, output_tokens, cached_tokens, llm_calls, tool_calls, "
            "spans, guardrails, prompt_version, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (trace_id, user_id, conversation_id, message_id, utc_day(now), status, code, ",".join(agents),
             duration_ms, input_tokens, output_tokens, cached_tokens, llm_calls, tool_calls,
             spans_json, json.dumps(guardrails or {}), prompt_version, now),
        )
        await self.db.commit()

    @staticmethod
    def _trace_row(row: aiosqlite.Row, *, spans: bool) -> dict[str, Any]:
        data = {
            "trace_id": row["trace_id"], "user_id": row["user_id"], "status": row["status"],
            "code": row["code"], "agents": [a for a in (row["agents"] or "").split(",") if a],
            "duration_ms": row["duration_ms"], "input_tokens": row["input_tokens"],
            "output_tokens": row["output_tokens"], "cached_tokens": row["cached_tokens"],
            "llm_calls": row["llm_calls"], "tool_calls": row["tool_calls"],
            "guardrails": json.loads(row["guardrails"] or "{}"),
            "prompt_version": row["prompt_version"], "created_at": row["created_at"],
        }
        if spans:
            data["spans"] = json.loads(row["spans"] or "[]")
        return data

    async def list_traces(self, *, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        sql, params = "SELECT * FROM traces", []
        if status:
            sql += " WHERE status = ?"
            params.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        async with self.db.execute(sql, params) as cursor:
            return [self._trace_row(row, spans=False) for row in await cursor.fetchall()]

    async def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        async with self.db.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)) as cursor:
            row = await cursor.fetchone()
        return self._trace_row(row, spans=True) if row else None

    async def metrics(self, days: int) -> dict[str, Any]:
        """Aggregates over the last `days` days. Counts and timings only."""
        cutoff = time.time() - days * 86400
        async with self.db.execute(
            "SELECT * FROM traces WHERE created_at >= ? ORDER BY created_at DESC LIMIT ?",
            (cutoff, _MAX_METRIC_ROWS),
        ) as cursor:
            rows = await cursor.fetchall()

        statuses: Counter = Counter()
        codes: Counter = Counter()
        guardrails: Counter = Counter()
        by_day: dict[str, dict[str, int]] = {}
        by_agent: dict[str, dict[str, int]] = {}
        tools: dict[str, dict[str, int]] = {}
        llm_ms: list[int] = []
        durations: list[int] = []
        users: set[str] = set()
        totals = {"input_tokens": 0, "output_tokens": 0, "cached_tokens": 0, "llm_calls": 0, "tool_calls": 0}
        route = {"calls": 0, "cache_hits": 0}

        for row in rows:
            statuses[row["status"]] += 1
            if row["code"]:
                codes[row["code"]] += 1
            users.add(row["user_id"])
            tokens = row["input_tokens"] + row["output_tokens"]
            for key in totals:
                totals[key] += row[key]
            if row["status"] == "ok":
                durations.append(row["duration_ms"])
            day = by_day.setdefault(row["day"], {"turns": 0, "errors": 0, "tokens": 0})
            day["turns"] += 1
            day["errors"] += row["status"] == "error"
            day["tokens"] += tokens
            for agent in (a for a in (row["agents"] or "").split(",") if a):
                entry = by_agent.setdefault(agent, {"turns": 0, "errors": 0, "tokens": 0})
                entry["turns"] += 1
                entry["errors"] += row["status"] == "error"
                entry["tokens"] += tokens
            for name, count in json.loads(row["guardrails"] or "{}").items():
                guardrails[name] += count
            for span in json.loads(row["spans"] or "[]"):
                attrs = span.get("attrs") or {}
                if span.get("kind") == "tool":
                    tool = tools.setdefault(span["name"], {"calls": 0, "errors": 0, "cache_hits": 0, "ms": 0})
                    tool["calls"] += 1
                    tool["errors"] += span.get("status") != "ok"
                    tool["cache_hits"] += bool(attrs.get("cache_hit"))
                    tool["ms"] += span.get("duration_ms", 0)
                elif span.get("kind") == "llm":
                    llm_ms.append(span.get("duration_ms", 0))
                elif span.get("kind") == "route" and attrs.get("method") in ("model", "cache"):
                    route["calls"] += 1
                    route["cache_hits"] += attrs.get("method") == "cache"

        async with self.db.execute(
            "SELECT rating, COUNT(*) AS n FROM feedback WHERE updated_at >= ? GROUP BY rating", (cutoff,)
        ) as cursor:
            feedback = {r["rating"]: r["n"] for r in await cursor.fetchall()}

        turns = len(rows)
        answered = statuses.get("ok", 0) + statuses.get("error", 0)
        return {
            "days": days, "turns": turns, "active_users": len(users),
            "statuses": dict(statuses), "error_codes": dict(codes),
            "error_rate": round(statuses.get("error", 0) / answered, 4) if answered else None,
            "latency_ms": {"p50": percentile(durations, 0.5), "p95": percentile(durations, 0.95)},
            "llm_latency_ms": {"p50": percentile(llm_ms, 0.5), "p95": percentile(llm_ms, 0.95)},
            "tokens": {**{k: totals[k] for k in ("input_tokens", "output_tokens", "cached_tokens")},
                       "cached_share": round(totals["cached_tokens"] / totals["input_tokens"], 3)
                       if totals["input_tokens"] else None},
            "llm_calls": totals["llm_calls"], "tool_calls": totals["tool_calls"],
            "by_day": [{"day": day, **values} for day, values in sorted(by_day.items())],
            "by_agent": by_agent,
            "tools": [
                {"tool": name, "calls": t["calls"], "errors": t["errors"], "cache_hits": t["cache_hits"],
                 "avg_ms": round(t["ms"] / t["calls"]) if t["calls"] else 0}
                for name, t in sorted(tools.items(), key=lambda item: -item[1]["calls"])
            ],
            "routing": route, "guardrails": dict(guardrails),
            "feedback": {"up": feedback.get("up", 0), "down": feedback.get("down", 0)},
            "truncated": turns >= _MAX_METRIC_ROWS,
        }

    # ── Feedback ─────────────────────────────────────────────────────────────
    async def set_feedback(self, user_id: str, message_id: str, rating: str | None,
                           comment: str = "") -> bool:
        """Rate one of the caller's own assistant messages. False when it is not theirs."""
        async with self.db.execute(
            "SELECT m.conversation_id, m.meta FROM messages m JOIN conversations c ON c.id = m.conversation_id "
            "WHERE m.id = ? AND m.role = 'assistant' AND c.user_id = ?",
            (message_id, user_id),
        ) as cursor:
            row = await cursor.fetchone()
        if row is None:
            return False
        if rating is None:
            await self.db.execute("DELETE FROM feedback WHERE message_id = ?", (message_id,))
        else:
            now = time.time()
            trace_id = json.loads(row["meta"] or "{}").get("trace_id")
            await self.db.execute(
                "INSERT INTO feedback (message_id, user_id, conversation_id, trace_id, rating, comment, "
                "created_at, updated_at) VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(message_id) DO UPDATE SET "
                "rating = excluded.rating, comment = excluded.comment, updated_at = excluded.updated_at",
                (message_id, user_id, row["conversation_id"], trace_id, rating, comment, now, now),
            )
        await self.db.commit()
        return True

    async def list_feedback(self, *, rating: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        sql, params = ("SELECT message_id, user_id, trace_id, rating, comment, updated_at FROM feedback", [])
        if rating:
            sql += " WHERE rating = ?"
            params.append(rating)
        sql += " ORDER BY updated_at DESC LIMIT ?"
        params.append(limit)
        async with self.db.execute(sql, params) as cursor:
            return [dict(row) for row in await cursor.fetchall()]
