"""Graph resilience policy: what is transient, retry/timeout policies, breakers.

Layers (outermost last): a per-dependency circuit breaker around each external call →
a per-node ``RetryPolicy`` (exponential backoff + jitter, transient errors only) → a
per-attempt ``TimeoutPolicy`` → the node's ``error_handler`` fallback once retries are
exhausted (or the circuit is open, which is never retried).
"""

from __future__ import annotations

import asyncio

from langgraph.errors import NodeTimeoutError
from langgraph.types import RetryPolicy, TimeoutPolicy
from sqlalchemy.exc import InterfaceError, OperationalError

from app.config import Settings, get_settings
from app.services.circuit_breaker import CircuitBreaker, CircuitOpenError, get_breaker
from app.services.llm_errors import classify_llm_error
from app.services.llm_wrapper import _provider_from_model

# classify_llm_error codes worth retrying; auth / validation / context errors are not.
TRANSIENT_LLM_CODES = frozenset(
    {"rate_limited", "timeout", "provider_unavailable", "incomplete_response"}
)

_TRANSIENT_TYPES = (
    asyncio.TimeoutError,
    TimeoutError,
    ConnectionError,
    NodeTimeoutError,
    OperationalError,
    InterfaceError,
)


def is_transient(exc: BaseException) -> bool:
    """True when retrying the same call may succeed."""
    if isinstance(exc, CircuitOpenError):
        return False
    if isinstance(exc, _TRANSIENT_TYPES):
        return True
    return classify_llm_error(exc).code in TRANSIENT_LLM_CODES


def retry_policy(settings: Settings | None = None) -> RetryPolicy:
    settings = settings or get_settings()
    return RetryPolicy(
        initial_interval=settings.GRAPH_RETRY_INITIAL_INTERVAL_S,
        backoff_factor=2.0,
        max_interval=10.0,
        max_attempts=settings.GRAPH_RETRY_MAX_ATTEMPTS,
        jitter=True,
        retry_on=is_transient,
    )


def node_timeout(seconds: float) -> TimeoutPolicy:
    return TimeoutPolicy(run_timeout=seconds)


def llm_breaker(model: str, settings: Settings | None = None) -> CircuitBreaker:
    settings = settings or get_settings()
    return get_breaker(
        f"llm:{_provider_from_model(model)}",
        failure_threshold=settings.GRAPH_BREAKER_FAILURE_THRESHOLD,
        reset_timeout=settings.GRAPH_BREAKER_RESET_TIMEOUT_S,
        is_failure=is_transient,
    )


def retrieval_breaker(settings: Settings | None = None) -> CircuitBreaker:
    settings = settings or get_settings()
    return get_breaker(
        "retrieval",
        failure_threshold=settings.GRAPH_BREAKER_FAILURE_THRESHOLD,
        reset_timeout=settings.GRAPH_BREAKER_RESET_TIMEOUT_S,
        is_failure=is_transient,
    )
