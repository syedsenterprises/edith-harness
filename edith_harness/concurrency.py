"""Concurrency limits: a bounded semaphore with stats and a timeout.

Use it to cap how many agent runs (or provider calls, or tool executions)
happen at once, so a burst of parallel DAG steps cannot stampede a
provider or exhaust a small machine. ``Harness(max_concurrent_runs=N)``
wires one in automatically; the limiter is also usable standalone::

    limiter = ConcurrencyLimiter(2, acquire_timeout=5)
    with limiter.slot():
        ...  # at most 2 of these at a time

Honest limit: this is a thread semaphore in one process. It does not
coordinate across processes or machines, and a run that recursively
starts another run on the same limiter with ``max_concurrent=1`` will
wait for itself — set ``acquire_timeout`` so that fails loudly instead
of deadlocking forever.
"""
from __future__ import annotations
import threading
from contextlib import contextmanager


class ConcurrencyLimitExceeded(RuntimeError):
    """No slot became free within ``acquire_timeout`` seconds."""


class ConcurrencyLimiter:
    def __init__(self, max_concurrent: int, *, acquire_timeout: float | None = None):
        if isinstance(max_concurrent, bool) or not isinstance(max_concurrent, int) \
                or max_concurrent < 1:
            raise ValueError("max_concurrent must be an int >= 1")
        if acquire_timeout is not None and acquire_timeout < 0:
            raise ValueError("acquire_timeout must be >= 0 or None")
        self.max_concurrent = max_concurrent
        self.acquire_timeout = acquire_timeout
        self._sem = threading.BoundedSemaphore(max_concurrent)
        self._lock = threading.Lock()
        self._active = 0
        self._peak = 0
        self._acquired = 0
        self._rejected = 0

    def acquire(self, timeout: float | None = None) -> None:
        """Take a slot, waiting up to ``timeout`` (default: the limiter's
        ``acquire_timeout``; None waits forever). Raises
        ConcurrencyLimitExceeded on timeout."""
        wait = self.acquire_timeout if timeout is None else timeout
        if wait is not None and wait < 0:
            raise ValueError("timeout must be >= 0 or None")
        ok = self._sem.acquire(timeout=wait) if wait is not None else self._sem.acquire()
        with self._lock:
            if ok:
                self._active += 1
                self._peak = max(self._peak, self._active)
                self._acquired += 1
            else:
                self._rejected += 1
        if not ok:
            raise ConcurrencyLimitExceeded(
                f"no concurrency slot free within {wait}s "
                f"(max_concurrent={self.max_concurrent})")

    def release(self) -> None:
        with self._lock:
            if self._active <= 0:
                raise RuntimeError("release() without a matching acquire()")
            self._active -= 1
        self._sem.release()

    @contextmanager
    def slot(self, timeout: float | None = None):
        self.acquire(timeout)
        try:
            yield self
        finally:
            self.release()

    def stats(self) -> dict:
        with self._lock:
            return {"max_concurrent": self.max_concurrent, "active": self._active,
                    "peak": self._peak, "acquired": self._acquired,
                    "rejected": self._rejected}
