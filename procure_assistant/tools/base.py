"""Tool framework: typed, read-only capabilities an agent may call.

A tool is a validated argument model plus an async handler that reads from the platform through
the user's own session. Handlers return plain data; this module bounds its size before
it reaches the model, and always reports when something was cut.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Awaitable, Callable

from pydantic import BaseModel, StringConstraints

from ..config import Settings
from ..gateway import GatewayClient, SessionCredentials

#: Platform record ids are object ids or numeric ids, so every id contains a digit.
#: That requirement is what keeps a literal route word out of an id position: an API may
#: have a GET route such as `/package/<some-action>` that writes, and a router would match
#: it in preference to `/package/{id}`. Anything else is refused before it can be placed
#: in a URL path.
RecordId = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64,
                      pattern=r"^[A-Za-z0-9_-]*[0-9][A-Za-z0-9_-]*$"),
]
#: SKU codes are free-form catalogue codes and may be letters only.
SkuCode = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$"),
]

_DROP_KEYS = frozenset({"_class", "password", "token", "secret"})
_ID_RE = re.compile(r"[A-Za-z0-9_-]{0,63}[0-9][A-Za-z0-9_-]{0,63}")


def is_record_id(value: object) -> bool:
    return isinstance(value, (str, int)) and bool(_ID_RE.fullmatch(str(value)))


_ID = r"[A-Za-z0-9_-]{0,63}[0-9][A-Za-z0-9_-]{0,63}"
_CODE = r"[A-Za-z0-9_-]{1,64}"
_P = "/api/procurement"
_C = "/api/catalogue"

#: The only platform paths a tool may read. Each was confirmed to perform no write, no
#: outbound sync and no blocking wait. A GET is not necessarily safe: an endpoint that
#: mutates or calls another system on read must stay off this list. Add a path only after
#: verifying its full call chain is read-only.
READ_ONLY_PATHS: tuple[re.Pattern[str], ...] = tuple(re.compile(p) for p in (
    f"{_P}/project",
    f"{_P}/project/list",
    f"{_P}/project/primary-details/{_ID}",
    f"{_P}/project/project-with-details/{_ID}",
    f"{_P}/project/parameter/all/{_ID}/{_ID}",
    # A read-only variant; any variant that writes on read must never be listed here.
    f"{_P}/project/head-count/room-count-details/read-only/{_ID}/{_ID}",
    f"{_P}/estimation/revision/list/{_ID}",
    f"{_P}/estimation/get-summary/{_ID}",
    f"{_P}/estimation/get-room-summary/{_ID}",
    f"{_P}/estimation/get-floor-summary/{_ID}",
    f"{_P}/e-catalog/get-subcategory-item-details/{_ID}/{_ID}",
    f"{_P}/boq/get-by-project/{_ID}/summary",
    f"{_P}/boq/item-aggregates/{_ID}",
    f"{_P}/boq/item-aggregates/{_ID}/sub-category/{_ID}",
    f"{_P}/boq/get-total-gsv/{_ID}",
    f"{_P}/boq/sync-errors/{_ID}",
    f"{_P}/boq/variation-sap-status/{_ID}",
    f"{_P}/package/list/{_ID}",
    f"{_P}/package/get-pr/{_ID}",
    f"{_P}/package/{_ID}",
    f"{_P}/package/extended/{_ID}",
    f"{_P}/package/get-counter/{_ID}",
    f"{_P}/package/actual-cogs/{_ID}",
    f"{_P}/package/active-package-details/{_ID}",
    f"{_P}/event/list/{_ID}",
    f"{_P}/event/{_ID}",
    f"{_C}/material-master/categories",
    f"{_C}/material-master/sub-categories",
    f"{_C}/sku/list",
    f"{_C}/sku/details/{_CODE}",
))


class PathNotAllowed(Exception):
    """A tool attempted to read a path that is not on the verified allow-list."""


def assert_read_only_path(path: str) -> None:
    if not any(pattern.fullmatch(path) for pattern in READ_ONLY_PATHS):
        raise PathNotAllowed(path)


@dataclass
class ToolContext:
    gateway: GatewayClient
    creds: SessionCredentials
    settings: Settings
    #: The synced cross-project index, when knowledge sync is enabled.
    knowledge: Any = None

    async def get(self, path: str, **params: Any) -> Any:
        assert_read_only_path(path)
        return await self.gateway.get_json(path, self.creds, params=params)


@dataclass
class ToolOutput:
    data: Any
    #: Human-readable provenance shown to the user, e.g. "BOQ summary".
    source: str
    #: Project this call resolved or used, remembered for follow-up questions.
    project: dict[str, Any] | None = None
    #: Extra facts computed in code (counts, totals) merged into the result.
    computed: dict[str, Any] = field(default_factory=dict)


Handler = Callable[[ToolContext, Any], Awaitable[ToolOutput]]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: Handler
    #: Present-tense phrase for the activity trail, e.g. "Reading the BOQ summary".
    activity: str

    def openai_schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        for prop in schema.get("properties", {}).values():
            prop.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


# ── Result shaping ───────────────────────────────────────────────────────────

def unwrap(payload: Any) -> Any:
    """Return the body of a `{data: ...}` style envelope, or the payload itself."""
    if isinstance(payload, dict):
        for key in ("data", "result", "response"):
            if key in payload and len(payload) <= 4 and isinstance(payload[key], (dict, list)):
                return payload[key]
    return payload


def rows_of(payload: Any) -> list[Any]:
    """Rows of a list response, whether bare, enveloped or paged."""
    body = unwrap(payload)
    if isinstance(body, list):
        return body
    if isinstance(body, dict):
        for key in ("content", "items", "list", "records", "rows", "data"):
            if isinstance(body.get(key), list):
                return body[key]
    return []


def pick(record: Any, *keys: str) -> dict[str, Any]:
    """Project a record onto the named keys, skipping absent or empty values."""
    if not isinstance(record, dict):
        return {}
    return {k: record[k] for k in keys if record.get(k) not in (None, "", [], {})}


def number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.replace(",", ""))
        except ValueError:
            return None
    return None


def total_of(rows: list[Any], key: str) -> float | None:
    """Sum of `key` over rows, or None when no row carries a numeric value."""
    values = [n for n in (number(r.get(key)) for r in rows if isinstance(r, dict)) if n is not None]
    return round(sum(values), 2) if values else None


def count_by(rows: list[Any], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        if isinstance(row, dict):
            label = str(row.get(key) if row.get(key) not in (None, "") else "UNSPECIFIED")
            counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def _compact(value: Any, max_items: int, path: str, cuts: list[dict[str, Any]]) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for key, item in value.items():
            if key in _DROP_KEYS:
                continue
            shaped = _compact(item, max_items, f"{path}.{key}" if path else str(key), cuts)
            if shaped in (None, "", [], {}):
                continue
            out[key] = shaped
        return out
    if isinstance(value, list):
        total = len(value)
        kept = value[:max_items]
        if total > max_items:
            cuts.append({"list": path or "(root)", "shown": max_items, "total": total})
        return [s for s in (_compact(i, max_items, f"{path}[]", cuts) for i in kept)
                if s not in (None, "", [], {})]
    if isinstance(value, str) and len(value) > 600:
        return value[:600] + "…"
    return value


def render_result(output: ToolOutput, settings: Settings) -> str:
    """Serialise a tool result for the model, bounded in rows and characters."""
    max_items = settings.max_tool_list_items
    limit = settings.max_tool_result_chars
    while True:
        cuts: list[dict[str, Any]] = []
        body: dict[str, Any] = {"source": output.source}
        if output.computed:
            body["computed"] = output.computed
        body["data"] = _compact(output.data, max_items, "", cuts)
        if cuts:
            body["truncated"] = cuts
            body["note"] = ("Lists were truncated to fit. Report the true totals above and "
                            "tell the user only part of the list is shown.")
        text = json.dumps(body, ensure_ascii=False, separators=(",", ":"), default=str)
        if len(text) <= limit or max_items <= 3:
            break
        max_items = max(3, max_items // 2)
    if len(text) > limit:
        text = json.dumps({
            "source": output.source,
            "computed": output.computed,
            "note": "The record is too large to show in full. Ask for a narrower slice "
                    "(a specific package, category or revision).",
            "data_preview": text[: max(0, limit - 400)],
        }, ensure_ascii=False, default=str)
    return text


def error_result(message: str) -> str:
    return json.dumps({"error": message}, ensure_ascii=False)
