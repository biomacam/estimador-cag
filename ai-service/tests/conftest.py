from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


@pytest.fixture(autouse=True)
def _disable_service_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the service-token middleware off for the whole suite.

    ``Settings`` reads the repo-root ``.env`` (the one docker compose uses), which
    carries an ``AI_SERVICE_TOKEN`` on any machine that also runs the Docker stack.
    Left alone, the middleware would switch on and every ``TestClient`` call would
    come back 401, since none of them sends the header. The middleware's own
    behaviour is covered in ``tests/test_service_token.py``, which sets the value
    on purpose.
    """
    monkeypatch.setattr(get_settings(), "AI_SERVICE_TOKEN", None)


@pytest.fixture(autouse=True)
def _reset_circuit_breakers() -> Iterator[None]:
    """Breakers are process-wide; never let one test's failures open another's."""
    from app.services.circuit_breaker import reset_breakers

    reset_breakers()
    yield
    reset_breakers()


@pytest.fixture(autouse=True)
def _disable_semantic_cache_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """Most tests hit the real endpoint via the ``client`` fixture, which resolves
    ``get_semantic_cache()`` per request. Against a real Redis Stack that cache is
    stateful and persists across tests/runs, so without this, identical
    descriptions across unrelated tests would leak cache hits between them. Tests
    that target the semantic cache itself exercise ``EstimationSemanticCache``
    directly instead of going through this dependency.
    """
    monkeypatch.setattr("app.dependencies.get_semantic_cache", lambda: None)


class _OfflineCompressionLlm:
    def complete_structured_chat(self, **kwargs):
        raise RuntimeError("no LLM in tests")


@pytest.fixture(autouse=True)
def _offline_history_compression(monkeypatch: pytest.MonkeyPatch) -> None:
    """History compression must never reach a real provider from tests: the summarizer
    swallows this error, so the window is still trimmed but no summary is built."""
    monkeypatch.setattr(
        "app.services.llm_service._compression_llm", lambda: _OfflineCompressionLlm()
    )
    # Same for the ACB Critic: on error it degrades to "accept with zero confidence".
    monkeypatch.setattr("app.services.llm_service._critic_llm", lambda: _OfflineCompressionLlm())


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Provide a FastAPI test client with the lifespan actually running.

    Using ``TestClient(app)`` outside a ``with`` block skips ``lifespan`` entirely
    (Starlette only runs it on ``__enter__``), which previously let a broken
    startup path go undetected. See ``/health``'s docstring for the invariant
    this fixture is meant to exercise: startup must succeed with no API key set.
    """
    with TestClient(app) as test_client:
        yield test_client

