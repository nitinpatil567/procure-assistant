"""Per-user request limits and per-turn execution budgets.

Request limits are in-memory (single process). Token budgets are derived from the
persisted usage table, so they survive restarts.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field

from .config import Settings


class LimitExceeded(Exception):
    def __init__(self, message: str, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.retry_after = retry_after


class RateLimiter:
    """Sliding-window request limiter plus a concurrency cap, per user."""

    def __init__(self, settings: Settings, clock=time.monotonic) -> None:
        self._per_minute = settings.rate_limit_per_minute
        self._max_concurrent = settings.max_concurrent_turns_per_user
        # A slot that was never released (a connection lost before the turn began) is
        # reclaimed after the longest a turn can run, so a user is never locked out.
        self._slot_lifetime = settings.turn_timeout_seconds + 30
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._active: dict[str, list[float]] = defaultdict(list)

    def acquire(self, user_id: str) -> None:
        now = self._clock()
        hits = self._hits[user_id]
        while hits and now - hits[0] >= 60:
            hits.popleft()
        self._active[user_id] = [t for t in self._active[user_id] if now - t < self._slot_lifetime]
        if len(self._active[user_id]) >= self._max_concurrent:
            raise LimitExceeded(
                "A previous question is still being answered. Please wait for it to finish.",
                retry_after=5,
            )
        if len(hits) >= self._per_minute:
            retry = max(1, int(60 - (now - hits[0])) + 1)
            raise LimitExceeded(
                f"You have reached the limit of {self._per_minute} questions per minute.",
                retry_after=retry,
            )
        hits.append(now)
        self._active[user_id].append(now)

    def release(self, user_id: str) -> None:
        if self._active[user_id]:
            self._active[user_id].pop(0)
        if not self._active[user_id] and not self._hits[user_id]:
            self._active.pop(user_id, None)
            self._hits.pop(user_id, None)


@dataclass
class TurnBudget:
    """Counts what one turn has spent and refuses work beyond its caps."""

    max_tool_calls: int
    tool_calls: int = 0
    llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    #: Input tokens the provider served from its prompt cache (a subset of input_tokens).
    cached_tokens: int = 0
    models: set[str] = field(default_factory=set)

    def take_tool_call(self) -> bool:
        """Reserve one tool call. False when the turn's allowance is exhausted."""
        if self.tool_calls >= self.max_tool_calls:
            return False
        self.tool_calls += 1
        return True

    def add_llm_usage(self, model: str, input_tokens: int, output_tokens: int,
                      cached_tokens: int = 0) -> None:
        self.llm_calls += 1
        self.input_tokens += max(0, input_tokens)
        self.output_tokens += max(0, output_tokens)
        self.cached_tokens += max(0, cached_tokens)
        self.models.add(model)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens
