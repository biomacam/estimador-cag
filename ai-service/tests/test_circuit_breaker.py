"""Unit tests for the in-process circuit breaker (injected clock, no sleeping)."""

from __future__ import annotations

import asyncio

import pytest

from app.services.circuit_breaker import (
    CLOSED,
    HALF_OPEN,
    OPEN,
    CircuitBreaker,
    CircuitOpenError,
)


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _boom():
    raise ConnectionError("down")


def _breaker(clock, **kwargs) -> CircuitBreaker:
    return CircuitBreaker("dep", failure_threshold=2, reset_timeout=10, clock=clock, **kwargs)


def test_opens_after_threshold_and_rejects_without_calling():
    clock = _Clock()
    breaker = _breaker(clock)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call_sync(_boom)
    assert breaker.state == OPEN

    called = []
    with pytest.raises(CircuitOpenError):
        breaker.call_sync(lambda: called.append(1))
    assert called == []


def test_success_resets_the_consecutive_failure_count():
    breaker = _breaker(_Clock())
    with pytest.raises(ConnectionError):
        breaker.call_sync(_boom)
    breaker.call_sync(lambda: "ok")
    with pytest.raises(ConnectionError):
        breaker.call_sync(_boom)
    assert breaker.state == CLOSED


def test_half_open_probe_closes_on_success_and_reopens_on_failure():
    clock = _Clock()
    breaker = _breaker(clock)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call_sync(_boom)

    clock.now = 10
    assert breaker.state == HALF_OPEN
    with pytest.raises(ConnectionError):  # the probe fails → open again, timer restarts
        breaker.call_sync(_boom)
    assert breaker.state == OPEN
    with pytest.raises(CircuitOpenError):
        breaker.call_sync(lambda: None)

    clock.now = 20
    assert breaker.call_sync(lambda: "ok") == "ok"
    assert breaker.state == CLOSED


def test_only_one_probe_is_let_through_while_half_open():
    clock = _Clock()
    breaker = _breaker(clock)
    for _ in range(2):
        with pytest.raises(ConnectionError):
            breaker.call_sync(_boom)
    clock.now = 10

    def _probe():
        with pytest.raises(CircuitOpenError):
            breaker.call_sync(lambda: None)  # concurrent call during the probe
        return "ok"

    assert breaker.call_sync(_probe) == "ok"


def test_errors_not_counted_as_failures_do_not_trip_the_circuit():
    breaker = _breaker(_Clock(), is_failure=lambda exc: isinstance(exc, ConnectionError))
    for _ in range(5):
        with pytest.raises(ValueError):
            breaker.call_sync(lambda: (_ for _ in ()).throw(ValueError("bad input")))
    assert breaker.state == CLOSED


def test_async_calls_share_the_same_state_machine():
    breaker = _breaker(_Clock())

    async def _aboom():
        raise ConnectionError("down")

    async def _run():
        for _ in range(2):
            with pytest.raises(ConnectionError):
                await breaker.call_async(_aboom)
        with pytest.raises(CircuitOpenError):
            await breaker.call_async(_aboom)

    asyncio.run(_run())
    assert breaker.state == OPEN
