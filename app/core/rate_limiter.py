
import math
import threading
import time

from collections import OrderedDict, deque

from fastapi import HTTPException, Request, status


class InMemoryRateLimiter:
    """
    Thread-safe, in-memory sliding-window rate limiter.

    Limits are tracked separately by endpoint and client IP.

    Expired buckets are periodically removed. Memory usage is
    bounded using least-recently-used bucket eviction.
    """

    MAX_BUCKETS = 10_000
    CLEANUP_INTERVAL_SECONDS = 60

    def __init__(self):
        self._attempts = OrderedDict()
        self._windows = {}
        self._lock = threading.Lock()
        self._last_cleanup = time.monotonic()

    def clear(self):
        """Clear all stored attempts. Primarily useful for tests."""
        with self._lock:
            self._attempts.clear()
            self._windows.clear()
            self._last_cleanup = time.monotonic()

    def _cleanup_expired(self, now: float) -> None:
        """Remove expired attempts using each bucket's own window."""

        for bucket_key in list(self._attempts.keys()):
            attempts = self._attempts[bucket_key]
            window_seconds = self._windows[bucket_key]

            cutoff = now - window_seconds

            while attempts and attempts[0] <= cutoff:
                attempts.popleft()

            if not attempts:
                del self._attempts[bucket_key]
                del self._windows[bucket_key]

    def check(
        self,
        request: Request,
        *,
        key: str,
        limit: int,
        window_seconds: int,
    ) -> None:
        if limit <= 0 or window_seconds <= 0:
            raise ValueError(
                "Rate-limit values must be positive."
            )

        client_ip = (
            request.client.host
            if request.client is not None
            else "unknown"
        )

        bucket_key = (key, client_ip)

        now = time.monotonic()

        with self._lock:

            # Periodically clean up expired records.
            if (
                now - self._last_cleanup
                >= self.CLEANUP_INTERVAL_SECONDS
            ):
                self._cleanup_expired(now)
                self._last_cleanup = now

            attempts = self._attempts.get(bucket_key)

            if attempts is None:

                # Keep memory usage bounded.
                if len(self._attempts) >= self.MAX_BUCKETS:
                    oldest_key, _ = self._attempts.popitem(
                        last=False
                    )
                    self._windows.pop(oldest_key, None)

                attempts = deque()

                self._attempts[bucket_key] = attempts
                self._windows[bucket_key] = window_seconds

            self._attempts.move_to_end(bucket_key)

            cutoff = now - window_seconds

            # Remove expired attempts from this client's bucket.
            while attempts and attempts[0] <= cutoff:
                attempts.popleft()

            if len(attempts) >= limit:
                retry_after = max(
                    1,
                    math.ceil(
                        attempts[0] + window_seconds - now
                    ),
                )

                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=(
                        "Too many requests. "
                        "Please try again later."
                    ),
                    headers={
                        "Retry-After": str(retry_after),
                    },
                )

            attempts.append(now)


auth_rate_limiter = InMemoryRateLimiter()


def login_rate_limit(request: Request) -> None:
    """Limit login attempts to five per minute per client IP."""

    auth_rate_limiter.check(
        request,
        key="login",
        limit=5,
        window_seconds=60,
    )


def registration_rate_limit(request: Request) -> None:
    """Limit registration attempts to three per hour per client IP."""

    auth_rate_limiter.check(
        request,
        key="registration",
        limit=3,
        window_seconds=3600,
    )
