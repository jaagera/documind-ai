
from starlette.requests import Request

from app.core.rate_limiter import InMemoryRateLimiter


def make_request(ip: str) -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/",
            "headers": [],
            "query_string": b"",
            "client": (ip, 12345),
            "server": ("testserver", 80),
            "scheme": "http",
        }
    )


def test_expired_buckets_are_cleaned_up(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.core.rate_limiter.time.monotonic",
        lambda: current_time[0],
    )

    # Initialize after mocking the clock.
    limiter = InMemoryRateLimiter()

    limiter.check(
        make_request("192.0.2.1"),
        key="registration",
        limit=3,
        window_seconds=3600,
    )

    # The first bucket is still active.
    current_time[0] = 3600.5

    limiter.check(
        make_request("192.0.2.2"),
        key="registration",
        limit=3,
        window_seconds=3600,
    )

    # Trigger global cleanup.
    current_time[0] = 3701.0

    limiter.check(
        make_request("192.0.2.3"),
        key="registration",
        limit=3,
        window_seconds=3600,
    )

    assert ("registration", "192.0.2.1") not in limiter._attempts
    assert ("registration", "192.0.2.2") in limiter._attempts
    assert ("registration", "192.0.2.3") in limiter._attempts


def test_bucket_count_is_bounded():
    limiter = InMemoryRateLimiter()
    limiter.MAX_BUCKETS = 2

    limiter.check(
        make_request("192.0.2.1"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    limiter.check(
        make_request("192.0.2.2"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    limiter.check(
        make_request("192.0.2.3"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    assert len(limiter._attempts) == 2
    assert ("login", "192.0.2.1") not in limiter._attempts
    assert ("login", "192.0.2.2") in limiter._attempts
    assert ("login", "192.0.2.3") in limiter._attempts


def test_recently_used_bucket_is_not_evicted_first():
    limiter = InMemoryRateLimiter()
    limiter.MAX_BUCKETS = 2

    limiter.check(
        make_request("192.0.2.1"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    limiter.check(
        make_request("192.0.2.2"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    # Reuse the first bucket to make it most recently used.
    limiter.check(
        make_request("192.0.2.1"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    limiter.check(
        make_request("192.0.2.3"),
        key="login",
        limit=5,
        window_seconds=60,
    )

    assert ("login", "192.0.2.1") in limiter._attempts
    assert ("login", "192.0.2.2") not in limiter._attempts
    assert ("login", "192.0.2.3") in limiter._attempts


def test_cleanup_respects_windows_longer_than_one_hour(monkeypatch):
    current_time = [100.0]

    monkeypatch.setattr(
        "app.core.rate_limiter.time.monotonic",
        lambda: current_time[0],
    )

    # Initialize after mocking the clock.
    limiter = InMemoryRateLimiter()

    limiter.check(
        make_request("192.0.2.10"),
        key="long-window",
        limit=3,
        window_seconds=7200,
    )

    # Trigger cleanup after one hour.
    current_time[0] = 3701.0

    limiter.check(
        make_request("192.0.2.11"),
        key="long-window",
        limit=3,
        window_seconds=7200,
    )

    # The first bucket must still exist.
    assert ("long-window", "192.0.2.10") in limiter._attempts

    # Trigger cleanup after the two-hour window expires.
    current_time[0] = 7301.0

    limiter.check(
        make_request("192.0.2.12"),
        key="long-window",
        limit=3,
        window_seconds=7200,
    )

    assert ("long-window", "192.0.2.10") not in limiter._attempts
