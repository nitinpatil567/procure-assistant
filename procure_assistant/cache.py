"""Small in-process caches.

What is cached, and why nothing else is:

* **Routing decisions.** Classifying a question needs no platform data, so an identical
  question in an identical context can reuse the earlier decision.
* **Tool reads, per user, for a few seconds.** Follow-up questions re-read the same
  project. The key includes the user id, so one person's read is never served to
  another, and the platform's own access checks are never bypassed.
* **Query embeddings**, for semantic search.

Full answers are deliberately *not* cached: they depend on live platform data and on each
user's access, so a cached answer could be stale or wrongly scoped.

Caches are per process and bounded; they are an optimisation, never a source of truth.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class TTLCache(Generic[T]):
    """Least-recently-used cache whose entries expire after `ttl` seconds."""

    def __init__(self, ttl: float, max_entries: int = 1000,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._ttl = ttl
        self._max = max(1, max_entries)
        self._clock = clock
        self._items: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @property
    def enabled(self) -> bool:
        return self._ttl > 0

    def get(self, key: str) -> T | None:
        if not self.enabled:
            return None
        entry = self._items.get(key)
        if entry is None or self._clock() - entry[0] >= self._ttl:
            if entry is not None:
                del self._items[key]
            self.misses += 1
            return None
        self._items.move_to_end(key)
        self.hits += 1
        return entry[1]

    def put(self, key: str, value: T) -> None:
        if not self.enabled:
            return
        self._items[key] = (self._clock(), value)
        self._items.move_to_end(key)
        while len(self._items) > self._max:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {"entries": len(self._items), "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / total, 3) if total else None}


def cache_key(*parts: Any) -> str:
    """Stable digest of JSON-serialisable parts. Keys never contain raw prompt text."""
    payload = json.dumps(parts, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()
