"""A sliding-window rate limiter for Phase 2b's Verified-arm run against
Groq's free tier (30 RPM). Injectable clock and sleep so this is tested
without a real 60-second wait.
"""

import pytest

from visual_verify.eval.rate_limit import RateLimiter


class FakeClock:
    def __init__(self, start: float = 0.0):
        self.now = start
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds


def test_rate_limiter_does_not_sleep_under_the_limit():
    clock = FakeClock()
    limiter = RateLimiter(max_per_minute=3, now=clock.time, sleep=clock.sleep)

    limiter.wait()
    limiter.wait()
    limiter.wait()

    assert clock.slept == []


def test_rate_limiter_sleeps_once_the_limit_is_hit_within_the_window():
    clock = FakeClock()
    limiter = RateLimiter(max_per_minute=2, now=clock.time, sleep=clock.sleep)

    limiter.wait()  # t=0
    clock.now = 10.0
    limiter.wait()  # t=10, 2 calls in the last 60s window
    clock.now = 15.0
    limiter.wait()  # t=15, 3rd call within 60s of the first -> must sleep

    assert len(clock.slept) == 1
    # First call was at t=0, window is 60s, so it must wait until t=60,
    # and the call at t=15 needs to sleep (60 - 15) = 45s.
    assert clock.slept[0] == 45.0


def test_rate_limiter_does_not_sleep_once_the_window_has_rolled_past():
    clock = FakeClock()
    limiter = RateLimiter(max_per_minute=1, now=clock.time, sleep=clock.sleep)

    limiter.wait()  # t=0
    clock.now = 61.0  # more than 60s later, the first call has aged out
    limiter.wait()

    assert clock.slept == []


def test_rate_limiter_rejects_a_non_positive_limit():
    with pytest.raises(ValueError):
        RateLimiter(max_per_minute=0)
