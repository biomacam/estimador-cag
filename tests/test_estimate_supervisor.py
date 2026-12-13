"""HTTP contract tests for the supervisor endpoint."""

from __future__ import annotations

import uuid
from contextlib import nullcontext
from types import SimpleNamespace

from fastapi.testclient import TestClient
from langgraph.types import Command

from app.main import app
from app.rag import security


class _FakeGraph:
    def __init__(self):
        self.calls = []

    async def ainvoke(self, state, config):
        self.calls.append((state, config))
        return {
            "status": "validated",
            "estimate": {"total_engineer_days": 10},
            "routing_history": [
                {
                    "step": 0,
                    "next_agent": "finish",
                    "reason": "validation completed",
                    "source": "llm",
                    "decision_confidence": 0.9,
                }
            ],
            "agent_contributions": [],
        }


class _PausedGraph:
    def __init__(self):
        self.pending = True
        self.resume_payload = None

    async def ainvoke(self, state, config):
        if isinstance(state, Command):
            self.resume_payload = state.resume
            self.pending = False
            return {
                "status": "validated",
                "estimate": {"total_engineer_days": 10},
                "human_decision": self.resume_payload,
                "routing_history": [],
                "agent_contributions": [],
            }
        return {
            "status": "needs_review",
            "estimate": {"total_engineer_days": 10},
            "routing_history": [],
            "agent_contributions": [],
            "__interrupt__": (
                SimpleNamespace(
                    value={
                        "gate": "low_confidence_review",
                        "reasons": ["confidence is below threshold"],
                        "confidence": 0.2,
                        "threshold": 0.6,
                        "estimate": {"total_engineer_days": 10},
                        "validation": {"ok": False},
                    }
                ),
            ),
        }

    async def aget_state(self, config):
        return SimpleNamespace(
            next=("human_review_gate",) if self.pending else (),
            created_at="2026-12-06",
            values={"status": "needs_review"},
            interrupts=(),
        )


def test_supervisor_endpoint_returns_route_trace_and_uses_namespaced_thread(
    monkeypatch,
):
    estimate_key = f"estimate-{uuid.uuid4()}"
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {"RETRIEVAL_API_KEY": "retrieval", "ESTIMATE_API_KEY": estimate_key},
        )(),
    )
    graph = _FakeGraph()
    monkeypatch.setattr(app.state, "supervisor_graph", graph, raising=False)
    monkeypatch.setattr(
        "app.routers.estimate_supervisor.log_stage",
        lambda *_args, **_kwargs: nullcontext(),
    )
    transcript = "We need a supplier portal with account management. " * 3

    client = TestClient(app)
    response = client.post(
        "/v1/estimate/supervisor",
        json={"transcript": transcript, "estimation_id": "sup-42"},
        headers={"X-API-Key": estimate_key},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["routing_history"][0]["next_agent"] == "finish"
    assert body["estimate"]["total_engineer_days"] == 10
    state, config = graph.calls[0]
    assert state == {"transcript": transcript, "estimation_id": "sup-42"}
    assert config["configurable"] == {"thread_id": "s14:sup-42"}


def test_supervisor_endpoint_reports_and_resumes_a_pending_review(monkeypatch):
    estimate_key = f"estimate-{uuid.uuid4()}"
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: type(
            "Settings",
            (),
            {"RETRIEVAL_API_KEY": "retrieval", "ESTIMATE_API_KEY": estimate_key},
        )(),
    )
    graph = _PausedGraph()
    monkeypatch.setattr(app.state, "supervisor_graph", graph, raising=False)
    monkeypatch.setattr(
        "app.routers.estimate_supervisor.log_stage",
        lambda *_args, **_kwargs: nullcontext(),
    )
    client = TestClient(app)
    headers = {"X-API-Key": estimate_key}
    transcript = "A supplier portal needs account management and reporting. " * 3

    paused = client.post(
        "/v1/estimate/supervisor",
        json={"transcript": transcript, "estimation_id": "sup-review"},
        headers=headers,
    )
    assert paused.status_code == 200
    assert paused.json()["status"] == "awaiting_human_review"
    assert paused.json()["pending_review"]["reasons"] == [
        "confidence is below threshold"
    ]

    resumed = client.post(
        "/v1/estimate/supervisor/sup-review/resume",
        json={"decision": "approve", "note": "reviewed"},
        headers=headers,
    )
    assert resumed.status_code == 200
    assert resumed.json()["status"] == "validated"
    assert graph.resume_payload == {"decision": "approve", "note": "reviewed"}

    again = client.post(
        "/v1/estimate/supervisor/sup-review/resume",
        json={"decision": "reject"},
        headers=headers,
    )
    assert again.status_code == 409
    assert graph.resume_payload == {"decision": "approve", "note": "reviewed"}
