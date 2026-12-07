"""Tracing and logging.

Every turn produces one trace: an ordered list of spans (routing, each model call,
each tool call, each guardrail stage) with its duration, outcome and token counts.
Traces are stored in SQLite and summarised by the admin metrics endpoint.

A trace records *what happened and how long it took*, never the prompt, the answer or
platform record content. That text lives only in the owner's conversation.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


def new_id() -> str:
    return uuid.uuid4().hex


@dataclass
class Span:
    kind: str                    # route | llm | tool | guardrail | synthesis
    name: str
    offset_ms: int
    agent: str | None = None
    duration_ms: int = 0
    status: str = "ok"
    attrs: dict[str, Any] = field(default_factory=dict)

    def set(self, **attrs: Any) -> None:
        self.attrs.update({k: v for k, v in attrs.items() if v is not None})

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"kind": self.kind, "name": self.name, "offset_ms": self.offset_ms,
                                "duration_ms": self.duration_ms, "status": self.status}
        if self.agent:
            data["agent"] = self.agent
        if self.attrs:
            data["attrs"] = self.attrs
        return data


class Trace:
    """Collects the spans and guardrail events of one turn."""

    MAX_SPANS = 200

    def __init__(self, trace_id: str | None = None, clock=time.monotonic) -> None:
        self.trace_id = trace_id or new_id()
        self._clock = clock
        self._started = clock()
        self.spans: list[Span] = []
        self.guardrails: Counter = Counter()

    @contextmanager
    def span(self, kind: str, name: str, *, agent: str | None = None, **attrs: Any) -> Iterator[Span]:
        started = self._clock()
        span = Span(kind, name, int((started - self._started) * 1000), agent)
        span.set(**attrs)
        if len(self.spans) < self.MAX_SPANS:
            self.spans.append(span)
        try:
            yield span
        except BaseException as exc:
            # The exception type only: messages can carry record content.
            span.status = "cancelled" if type(exc).__name__ == "CancelledError" else "error"
            span.attrs.setdefault("error", type(exc).__name__)
            raise
        finally:
            span.duration_ms = int((self._clock() - started) * 1000)

    def guard(self, stage: str, events: Counter | dict[str, int] | None) -> None:
        for name, count in (events or {}).items():
            if count:
                self.guardrails[f"{stage}.{name}"] += int(count)

    def spans_json(self) -> str:
        return json.dumps([span.as_dict() for span in self.spans], separators=(",", ":"), default=str)


# ── Logging ──────────────────────────────────────────────────────────────────

_SECRET_IN_LOG = re.compile(
    r"(sk-[A-Za-z0-9_\-]{12,}|eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}"
    r"|Bearer\s+[A-Za-z0-9._~+/=\-]{16,}|(?i:authorization)\W{1,4}\w+\s+\S+|PLATFORMSESSION=[^;\s]+)"
)


class RedactingFilter(logging.Filter):
    """Adds the request id to every record and masks anything shaped like a secret.

    The service never logs credentials on purpose. This is the net under that rule: a
    library or a future change that logs a header by mistake is caught here.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = request_id_var.get()
        try:
            message = record.getMessage()
        except Exception:
            return True
        cleaned = _SECRET_IN_LOG.sub("[redacted]", message)
        if cleaned != message:
            record.msg, record.args = cleaned, None
        return True


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname, "logger": record.name,
            "request_id": getattr(record, "request_id", "-"), "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class RedactingHandler(logging.StreamHandler):
    """Masks secrets in the complete output line, so exception text is covered too."""

    def format(self, record: logging.LogRecord) -> str:
        return _SECRET_IN_LOG.sub("[redacted]", super().format(record))


def configure_logging(level: str = "INFO", fmt: str = "text") -> None:
    handler = RedactingHandler()
    handler.addFilter(RedactingFilter())
    handler.setFormatter(JsonFormatter() if fmt == "json" else logging.Formatter(
        "%(asctime)s %(levelname)s %(name)s [%(request_id)s] %(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # The server's own loggers ship with separate handlers: route them through ours.
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        server_logger = logging.getLogger(name)
        server_logger.handlers[:] = []
        server_logger.propagate = True


def percentile(values: list[int], fraction: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))]
