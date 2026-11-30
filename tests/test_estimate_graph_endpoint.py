"""Tests for ``POST /v1/estimate/graph``.

The compiled graph is replaced on ``app.state`` by a fake, so the focus is the
transport boundary: auth, validation, 503 without a graph, 502 on failure, the
thread_id handed to the checkpointer and the serialized terminal state.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
import structlog
from fastapi.testclient import TestClient

from app.main import app
from app.rag import security

GRAPH = "/v1/estimate/graph"
_BODY = {"transcript": "We need a logistics platform. " * 10}


@pytest.fixture(autouse=True)
def _no_structlog_logger_cache():
    """Keep ``log_stage`` from caching the shared RAG logger in these tests.

    An earlier lifespan may have left ``cache_logger_on_first_use=True``; a logger
    cached here would keep that processor list after the next lifespan
    reconfigures logging, and later ``capture_logs()`` tests would miss its events.
    """
    previous = structlog.get_config()["cache_logger_on_first_use"]
    structlog.configure(cache_logger_on_first_use=False)
    yield
    structlog.configure(cache_logger_on_first_use=previous)


class _FakeGraph:
    def __init__(self, result: dict | None = None, error: Exception | None = None):
        self.result = result or {}
        self.error = error
        self.calls: list[tuple[dict, dict]] = []

    async def ainvoke(self, state, config):
        self.calls.append((state, config))
        if self.error:
            raise self.error
        return self.result


@pytest.fixture
def key(monkeypatch) -> str:
    est_key = f"estimate-{uuid.uuid4()}"
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(
            RETRIEVAL_API_KEY="retrieval", ESTIMATE_API_KEY=est_key
        ),
    )
    return est_key


@pytest.fixture
def api(monkeypatch):
    # No lifespan: app.state.graph is whatever each test installs.
    monkeypatch.setattr(app.state, "graph", None, raising=False)
    return TestClient(app)


def _h(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


def test_graph_endpoint_requires_the_estimate_key(api, key, monkeypatch):
    monkeypatch.setattr(app.state, "graph", _FakeGraph({"status": "validated"}))

    assert api.post(GRAPH, json=_BODY).status_code == 401
    assert api.post(GRAPH, json=_BODY, headers=_h("retrieval")).status_code == 401
    assert api.post(GRAPH, json=_BODY, headers=_h(key)).status_code == 200


@pytest.mark.parametrize(
    "body",
    [
        {"transcript": "too short"},
        {"transcript": "x" * 50_001},
        {**_BODY, "estimation_id": "x" * 129},
    ],
)
def test_invalid_payload_is_422_before_the_graph_runs(api, key, monkeypatch, body):
    graph = _FakeGraph()
    monkeypatch.setattr(app.state, "graph", graph)

    assert api.post(GRAPH, json=body, headers=_h(key)).status_code == 422
    assert graph.calls == []


def test_missing_graph_is_503(api, key):
    assert api.post(GRAPH, json=_BODY, headers=_h(key)).status_code == 503


def test_graph_failure_is_502_without_leaking_details(api, key, monkeypatch):
    monkeypatch.setattr(
        app.state, "graph", _FakeGraph(error=RuntimeError("LLM exploded"))
    )

    r = api.post(GRAPH, json=_BODY, headers=_h(key))

    assert r.status_code == 502
    assert "LLM exploded" not in r.text


def test_graph_run_returns_terminal_state_and_uses_estimation_id_as_thread(
    api, key, monkeypatch
):
    graph = _FakeGraph(
        {
            "status": "needs_review",
            "estimate": {"total_engineer_days": 32, "components": []},
            "requirements": ["SAP integration"],
            "components": [{"name": "SAP integration", "category": "integration"}],
            "budget_matches": [
                {
                    "component": "SAP integration",
                    "reference_budget_id": "BUD-1",
                    "amount": 160.0,
                    "distance": 0.1,
                }
            ],
            "errors": ["Total 32d does not match the sum of components (20d)."],
        }
    )
    monkeypatch.setattr(app.state, "graph", graph)

    r = api.post(GRAPH, json={**_BODY, "estimation_id": "est-42"}, headers=_h(key))

    assert r.status_code == 200
    body = r.json()
    assert body["estimation_id"] == "est-42"
    assert body["status"] == "needs_review"
    assert body["budget_matches"][0]["amount"] == 160.0
    assert body["errors"]
    state, config = graph.calls[0]
    assert state == {"transcript": _BODY["transcript"], "estimation_id": "est-42"}
    assert config == {"configurable": {"thread_id": "est-42"}}


def test_omitted_estimation_id_gets_a_fresh_uuid(api, key, monkeypatch):
    graph = _FakeGraph({})
    monkeypatch.setattr(app.state, "graph", graph)

    body = api.post(GRAPH, json=_BODY, headers=_h(key)).json()

    assert uuid.UUID(body["estimation_id"])
    assert graph.calls[0][1]["configurable"]["thread_id"] == body["estimation_id"]
    assert body["status"] == "needs_review"  # no status set → conservative default
