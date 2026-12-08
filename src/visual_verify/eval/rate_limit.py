"""A sliding-window rate limiter, used by Phase 2b's Verified-arm run to
stay under Groq's free-tier request cap. A simple sleep-based limiter is
deliberate -- this is a one-off local research run, not a service with
SLOs, per the S7 Phase 2 design's Section 5.
"""

import time as _time
from collections.abc import Callable
from dataclasses import dataclass, field

WINDOW_SECONDS = 60.0


@dataclass
class RateLimiter:
    max_per_minute: int
    now: Callable[[], float] = _time.monotonic
    sleep: Callable[[float], None] = _time.sleep
    _calls: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_per_minute < 1:
            raise ValueError(f"max_per_minute must be at least 1, got {self.max_per_minute}")

    def wait(self) -> None:
        """Block, if needed, so this call plus the last minute's calls stay
        at or under max_per_minute. Call this once, right before each rate-
        limited request."""
        cutoff = self.now() - WINDOW_SECONDS
        self._calls = [t for t in self._calls if t > cutoff]
        if len(self._calls) >= self.max_per_minute:
            sleep_for = WINDOW_SECONDS - (self.now() - self._calls[0])
            if sleep_for > 0:
                self.sleep(sleep_for)
            cutoff = self.now() - WINDOW_SECONDS
            self._calls = [t for t in self._calls if t > cutoff]
        self._calls.append(self.now())
