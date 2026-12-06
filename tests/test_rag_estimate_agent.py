"""Tests for ``/v1/estimate/agent/{structure,hours}``.

Network-free: the conductor and the async OpenAI client are stubbed, so the focus
is the transport boundary — auth (401), validation (422), misconfiguration (500),
failures (502), overrides passed through and the serialized response + trace.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import app.routers.rag_estimate_agent as agent_router
from app.main import app
from app.rag import security
from app.rag.schemas import (
    Estimate,
    GenerateResult,
    TaskHoursEstimate,
    TaskHoursResult,
    TaskItem,
    WorkModule,
)
from app.rag.validation import verify_citations
from app.schemas.agent_trace import AgentStep, AgentTrace

RET_KEY = "retrieval-secret"
STRUCTURE = "/v1/estimate/agent/structure"
HOURS = "/v1/estimate/agent/hours"
_QUERY = {"query": {"function": "A SaaS billing platform", "technologies": ["Rails"]}}
_MODULES = {"modules": [{"name": "Auth", "tasks": [{"name": "OAuth backend"}]}]}


def _trace(tool: str) -> AgentTrace:
    return AgentTrace(
        steps=[AgentStep(step=1, tool=tool, tool_args={}, observation="ok")]
    )


def _canned_structure() -> GenerateResult:
    estimate = Estimate(
        modules=[WorkModule(name="Auth", tasks=[TaskItem(name="OAuth backend")])],
        confidence="medium",
        reasoning="Standard shape.",
    )
    return GenerateResult(
        estimate=estimate,
        citation_report=verify_citations(estimate, set()),
        coherent=True,
        agent_trace=_trace("propose_structure"),
    )


def _canned_hours() -> TaskHoursResult:
    return TaskHoursResult(
        tasks=[
            TaskHoursEstimate(
                module="Auth",
                task="OAuth backend",
                estimated_hours=120,
                reliability=0.7,
                has_match=True,
            )
        ],
        agent_trace=_trace("search_budgets"),
    )


@pytest.fixture
def key(monkeypatch) -> str:
    # A fresh key per test keeps the per-key rate limit from leaking across tests.
    est_key = f"estimate-{uuid.uuid4()}"
    monkeypatch.setattr(
        security,
        "get_settings",
        lambda: SimpleNamespace(RETRIEVAL_API_KEY=RET_KEY, ESTIMATE_API_KEY=est_key),
    )
    return est_key


@pytest.fixture
def captured(monkeypatch) -> dict:
    calls: dict = {}

    async def fake_structure(query, **kwargs):
        calls["structure"] = {"query": query, **kwargs}
        return _canned_structure()

    async def fake_hours(modules, **kwargs):
        calls["hours"] = {"modules": modules, **kwargs}
        return _canned_hours()

    monkeypatch.setattr(agent_router, "get_async_openai_client", lambda: object())
    monkeypatch.setattr(agent_router, "get_embedder", lambda: object())
    monkeypatch.setattr(agent_router, "agent_propose_structure", fake_structure)
    monkeypatch.setattr(agent_router, "agent_estimate_task_hours", fake_hours)
    return calls


@pytest.fixture
def api() -> TestClient:
    return TestClient(app)


def _h(key: str) -> dict[str, str]:
    return {"X-API-Key": key}


@pytest.mark.parametrize("path,body", [(STRUCTURE, _QUERY), (HOURS, _MODULES)])
def test_agent_endpoints_require_the_estimate_key(api, key, captured, path, body):
    assert api.post(path, json=body).status_code == 401
    assert api.post(path, json=body, headers=_h(RET_KEY)).status_code == 401
    assert api.post(path, json=body, headers=_h(key)).status_code == 200


@pytest.mark.parametrize(
    "path,body",
    [
        (STRUCTURE, {}),
        (STRUCTURE, {**_QUERY, "persona": "x" * 2001}),
        (HOURS, {"modules": []}),
        (HOURS, {**_MODULES, "search_top_k": 999}),
        (HOURS, {"modules": [{"name": "Auth", "tasks": [{"name": "x" * 201}]}]}),
    ],
)
def test_invalid_payloads_are_422_before_the_agent_runs(api, key, captured, path, body):
    assert api.post(path, json=body, headers=_h(key)).status_code == 422
    assert captured == {}


def test_structure_returns_estimate_and_trace_with_settings_defaults(
    api, key, captured
):
    r = api.post(STRUCTURE, json=_QUERY, headers=_h(key))

    assert r.status_code == 200
    body = r.json()
    assert body["estimate"]["modules"][0]["tasks"][0]["engineer_days"] is None
    assert body["agent_trace"]["steps"][0]["tool"] == "propose_structure"
    call = captured["structure"]
    assert call["query"].function == "A SaaS billing platform"
    assert call["model"] == agent_router.get_settings().AGENT_MODEL
    assert call["persona"] is None


def test_hours_returns_tasks_and_passes_overrides_through(api, key, captured):
    r = api.post(
        HOURS,
        json={
            **_MODULES,
            "model": "gpt-5-mini",
            "reasoning_effort": "low",
            "max_iterations": 4,
            "search_top_k": 7,
            "search_distance_threshold": 0.42,
            "persona": "Be conservative.",
        },
        headers=_h(key),
    )

    assert r.status_code == 200
    body = r.json()
    assert body["tasks"][0]["estimated_hours"] == 120
    assert body["agent_trace"]["steps"][0]["tool"] == "search_budgets"
    call = captured["hours"]
    assert (call["model"], call["reasoning_effort"], call["max_iterations"]) == (
        "gpt-5-mini",
        "low",
        4,
    )
    assert (call["top_k"], call["distance_threshold"]) == (7, 0.42)
    assert call["persona"] == "Be conservative."


def test_hours_leaves_search_knobs_null_for_settings_fallback(api, key, captured):
    assert api.post(HOURS, json=_MODULES, headers=_h(key)).status_code == 200

    call = captured["hours"]
    assert (call["top_k"], call["distance_threshold"]) == (None, None)
    assert call["max_iterations"] == agent_router.get_settings().AGENT_MAX_ITERATIONS


@pytest.mark.parametrize("path,body", [(STRUCTURE, _QUERY), (HOURS, _MODULES)])
def test_missing_async_client_is_500(api, key, captured, monkeypatch, path, body):
    monkeypatch.setattr(agent_router, "get_async_openai_client", lambda: None)

    assert api.post(path, json=body, headers=_h(key)).status_code == 500


def test_hours_missing_embedder_is_500(api, key, captured, monkeypatch):
    monkeypatch.setattr(agent_router, "get_embedder", lambda: None)

    assert api.post(HOURS, json=_MODULES, headers=_h(key)).status_code == 500


@pytest.mark.parametrize(
    "path,body,target",
    [
        (STRUCTURE, _QUERY, "agent_propose_structure"),
        (HOURS, _MODULES, "agent_estimate_task_hours"),
    ],
)
def test_agent_failure_maps_to_502(api, key, captured, monkeypatch, path, body, target):
    async def boom(*args, **kwargs):
        raise RuntimeError("responses API down")

    monkeypatch.setattr(agent_router, target, boom)
    r = api.post(path, json=body, headers=_h(key))

    assert r.status_code == 502
    assert "responses API down" not in r.text
