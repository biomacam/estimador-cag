"""Minimal in-process circuit breaker.

CLOSED → OPEN after ``failure_threshold`` consecutive counted failures; OPEN rejects
calls immediately with :class:`CircuitOpenError` until ``reset_timeout`` elapses, then
HALF_OPEN lets ONE probe through: success closes the circuit, failure re-opens it.

State is per process (not shared between workers). Thread-safe, because the sync LLM
wrapper runs in worker threads (``asyncio.to_thread``).
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import structlog

log = structlog.get_logger()

T = TypeVar("T")

CLOSED = "closed"
OPEN = "open"
HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """The dependency's circuit is open: the call was rejected without being made."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Circuit '{name}' is open.")
        self.name = name


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        reset_timeout: float = 30.0,
        is_failure: Callable[[BaseException], bool] = lambda exc: True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.reset_timeout = reset_timeout
        self._is_failure = is_failure
        self._clock = clock
        self._lock = threading.Lock()
        self._state = CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._probe_in_flight = False

    @property
    def state(self) -> str:
        with self._lock:
            if self._state == OPEN and self._clock() - self._opened_at >= self.reset_timeout:
                return HALF_OPEN
            return self._state

    def _acquire(self) -> None:
        with self._lock:
            if self._state == OPEN:
                if self._clock() - self._opened_at < self.reset_timeout:
                    raise CircuitOpenError(self.name)
                self._state = HALF_OPEN
                log.info("circuit_half_open", circuit=self.name)
            if self._state == HALF_OPEN:
                if self._probe_in_flight:
                    raise CircuitOpenError(self.name)
                self._probe_in_flight = True

    def _on_success(self) -> None:
        with self._lock:
            if self._state != CLOSED:
                log.info("circuit_closed", circuit=self.name)
            self._state = CLOSED
            self._failures = 0
            self._probe_in_flight = False

    def _on_error(self, exc: BaseException) -> None:
        with self._lock:
            was_probe = self._probe_in_flight
            self._probe_in_flight = False
            if isinstance(exc, asyncio.CancelledError):
                return  # cancelled (e.g. node timeout): says nothing about the dependency
            if not self._is_failure(exc):
                # A non-counted error (e.g. a validation failure) proves the dependency
                # answered, so a half-open probe still closes the circuit.
                if was_probe:
                    self._state = CLOSED
                    self._failures = 0
                return
            self._failures += 1
            if self._state == HALF_OPEN or self._failures >= self.failure_threshold:
                self._state = OPEN
                self._opened_at = self._clock()
                log.warning(
                    "circuit_opened",
                    circuit=self.name,
                    failures=self._failures,
                    error_type=type(exc).__name__,
                )

    def call_sync(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        self._acquire()
        try:
            result = fn(*args, **kwargs)
        except BaseException as exc:
            self._on_error(exc)
            raise
        self._on_success()
        return result

    async def call_async(
        self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any
    ) -> T:
        self._acquire()
        try:
            result = await fn(*args, **kwargs)
        except BaseException as exc:
            self._on_error(exc)
            raise
        self._on_success()
        return result


_breakers: dict[str, CircuitBreaker] = {}
_registry_lock = threading.Lock()


def get_breaker(
    name: str,
    *,
    failure_threshold: int,
    reset_timeout: float,
    is_failure: Callable[[BaseException], bool] = lambda exc: True,
) -> CircuitBreaker:
    """Process-wide breaker per dependency name (created on first use)."""
    with _registry_lock:
        breaker = _breakers.get(name)
        if breaker is None:
            breaker = CircuitBreaker(
                name,
                failure_threshold=failure_threshold,
                reset_timeout=reset_timeout,
                is_failure=is_failure,
            )
            _breakers[name] = breaker
        return breaker


def reset_breakers() -> None:
    """Forget every breaker (tests)."""
    with _registry_lock:
        _breakers.clear()
