"""Network-free tests for the hand-built supervisor graph."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import anyio
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.graph.supervisor import build as supervisor_build
from app.graph.supervisor import gate as gate_module
from app.graph.supervisor import supervisor as supervisor_module
from app.graph.supervisor.agents import _confidence_score
from app.graph.supervisor.schemas import SupervisorDecision
from app.graph.supervisor.supervisor import _fallback_next, _is_legal


class _ScriptedRouter:
    def __init__(self, decisions: list[str]):
        self.decisions = iter(decisions)

    def complete_structured(self, **kwargs):
        return (
            SupervisorDecision(
                next_agent=next(self.decisions),
                reason="scripted test route",
                confidence=0.9,
            ),
            {},
        )


def _disable_logfire(monkeypatch):
    monkeypatch.setattr(
        supervisor_module.logfire,
        "span",
        lambda *_args, **_kwargs: nullcontext(),
    )
    monkeypatch.setattr(
        supervisor_module,
        "get_settings",
        lambda: SimpleNamespace(
            SUPERVISOR_MAX_STEPS=8,
            SUPERVISOR_ROUTER_MODEL="test-router",
            GRAPH_HITL_ENABLED=False,
        ),
    )
    monkeypatch.setattr(
        gate_module,
        "get_settings",
        lambda: SimpleNamespace(
            SUPERVISOR_CONFIDENCE_THRESHOLD=0.6,
            SUPERVISOR_MIN_GROUNDED_RATIO=0.5,
        ),
    )


def test_supervisor_rejects_an_agent_whose_inputs_are_not_ready(monkeypatch):
    _disable_logfire(monkeypatch)
    monkeypatch.setattr(
        "app.dependencies.get_llm_wrapper",
        lambda: _ScriptedRouter(["budget_searcher"]),
    )

    async def run():
        return await supervisor_module.supervisor({"transcript": "x" * 100})

    command = anyio.run(run)

    assert command.goto == "requirements_extractor"
    assert command.update["routing_history"] == [
        {
            "step": 0,
            "next_agent": "requirements_extractor",
            "reason": "illegal route 'budget_searcher'; selected 'requirements_extractor' by dependency order",
            "source": "fallback",
            "decision_confidence": 0.9,
        }
    ]


def test_empty_search_result_does_not_repeat_the_budget_agent():
    state = {
        "transcript": "x" * 100,
        "components": [{"name": "API", "category": "backend"}],
        "budget_matches": [],
        "routing_history": [
            {"step": 0, "next_agent": "requirements_extractor"},
            {"step": 1, "next_agent": "budget_searcher"},
        ],
    }

    assert not _is_legal("budget_searcher", state)
    assert _fallback_next(state) == "estimate_generator"


def test_confidence_is_scaled_by_grounding_and_validation_issues():
    high_model_confidence = {"confidence": "high"}

    assert _confidence_score(high_model_confidence, [], grounded=0, total=2) == 0.0
    assert _confidence_score(high_model_confidence, [], grounded=2, total=2) == 0.9
    assert (
        _confidence_score(high_model_confidence, ["range issue"], grounded=2, total=2)
        == 0.8
    )


def test_supervisor_graph_routes_workers_and_returns_the_audit_trail(monkeypatch):
    _disable_logfire(monkeypatch)
    scripted_router = _ScriptedRouter(
        [
            "requirements_extractor",
            "budget_searcher",
            "estimate_generator",
            "coherence_validator",
            "finish",
        ]
    )
    monkeypatch.setattr(
        "app.dependencies.get_llm_wrapper",
        lambda: scripted_router,
    )

    async def extract(_state):
        return {
            "requirements": ["Supplier portal"],
            "components": [{"name": "Portal", "category": "frontend"}],
        }

    async def search(_state):
        return {
            "budget_matches": [
                {
                    "component": "Portal",
                    "reference_budget_id": "B-1",
                    "amount": 80.0,
                    "distance": 0.1,
                }
            ]
        }

    async def estimate(_state):
        return {
            "estimate": {
                "components": [{"name": "Portal", "engineer_days": 10}],
                "total_engineer_days": 10,
            }
        }

    async def validate(_state):
        return {
            "status": "validated",
            "validation": {"ok": True, "issues": []},
            "confidence": 0.9,
            "out_of_range": False,
            "grounded_components": 1,
        }

    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "requirements_extractor", extract
    )
    monkeypatch.setitem(supervisor_build.AGENT_NODES, "budget_searcher", search)
    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "estimate_generator", estimate
    )
    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "coherence_validator", validate
    )

    async def run():
        graph = supervisor_build.build_supervisor_graph(MemorySaver())
        return await graph.ainvoke(
            {"transcript": "x" * 100, "estimation_id": "supervisor-test"},
            {"configurable": {"thread_id": "s14:supervisor-test"}},
        )

    result = anyio.run(run)

    assert result["status"] == "validated"
    assert result["estimate"]["total_engineer_days"] == 10
    assert [record["next_agent"] for record in result["routing_history"]] == [
        "requirements_extractor",
        "budget_searcher",
        "estimate_generator",
        "coherence_validator",
        "finish",
    ]
    assert all(record["source"] == "llm" for record in result["routing_history"])


def test_ungrounded_run_pauses_and_resumes_with_an_audited_decision(monkeypatch):
    _disable_logfire(monkeypatch)
    scripted_router = _ScriptedRouter(
        [
            "requirements_extractor",
            "budget_searcher",
            "estimate_generator",
            "coherence_validator",
            "finish",
        ]
    )
    monkeypatch.setattr(
        "app.dependencies.get_llm_wrapper", lambda: scripted_router
    )

    async def extract(_state):
        return {
            "requirements": ["Supplier portal"],
            "components": [{"name": "Portal", "category": "frontend"}],
        }

    async def search(_state):
        return {"budget_matches": []}

    async def estimate(_state):
        return {
            "estimate": {
                "components": [{"name": "Portal", "engineer_days": 10}],
                "total_engineer_days": 10,
                "confidence": "low",
            }
        }

    async def validate(_state):
        return {
            "status": "needs_review",
            "validation": {"ok": False, "issues": ["no references"]},
            "confidence": 0.1,
            "out_of_range": False,
            "grounded_components": 0,
        }

    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "requirements_extractor", extract
    )
    monkeypatch.setitem(supervisor_build.AGENT_NODES, "budget_searcher", search)
    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "estimate_generator", estimate
    )
    monkeypatch.setitem(
        supervisor_build.AGENT_NODES, "coherence_validator", validate
    )
    graph = supervisor_build.build_supervisor_graph(MemorySaver())
    config = {"configurable": {"thread_id": "s14:paused-run"}}

    paused = anyio.run(
        graph.ainvoke,
        {"transcript": "x" * 100, "estimation_id": "paused-run"},
        config,
    )

    assert paused["__interrupt__"][0].value["gate"] == "low_confidence_review"
    assert len(paused["__interrupt__"][0].value["reasons"]) == 2
    assert paused["routing_history"][-1]["next_agent"] == "finish"
    checkpoint = anyio.run(graph.aget_state, config)
    assert checkpoint.next == ("human_review_gate",)
    assert checkpoint.values["confidence"] == 0.1

    completed = anyio.run(
        graph.ainvoke,
        Command(resume={"decision": "approve", "note": "reviewed"}),
        config,
    )

    assert completed["status"] == "validated"
    assert completed["human_decision"]["note"] == "reviewed"
    assert completed["needs_human_review"] is True
    assert sum(
        row["action"] == "review_decision"
        for row in completed["agent_contributions"]
    ) == 1
