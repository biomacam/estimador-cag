"""Network-free tests for the conservative-vs-aggressive competition pattern."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import anyio
import pytest
from langgraph.checkpoint.memory import MemorySaver

from app.graph.supervisor import agents, competition
from app.graph.supervisor import build as supervisor_build
from app.graph.supervisor import gate as gate_module
from app.graph.supervisor import supervisor as supervisor_module
from app.graph.supervisor.schemas import (
    EstimateProposal,
    SupervisorDecision,
    SynthesizedEstimate,
)


class _FakeWrapper:
    """Answers each structured call by response model; records the prompts it saw."""

    def __init__(self, conservative: int, aggressive: int, routes=()):
        self.conservative = conservative
        self.aggressive = aggressive
        self.routes = iter(routes)
        self.calls: list[dict] = []

    def complete_structured(self, *, system_prompt, user_message, response_model, **_):
        self.calls.append(
            {"system": system_prompt, "user": user_message, "model": response_model}
        )
        if response_model is SupervisorDecision:
            return SupervisorDecision(next_agent=next(self.routes), reason="scripted"), {}
        if response_model is EstimateProposal:
            conservative = "RISK-FIRST" in system_prompt
            return EstimateProposal(
                # Deliberately wrong stance: the node must pin its own label.
                stance="aggressive",
                total_engineer_days=self.conservative if conservative else self.aggressive,
                reasoning="scripted",
            ), {}
        if response_model is SynthesizedEstimate:
            return SynthesizedEstimate(
                low=self.aggressive,
                high=self.conservative,
                open_questions=["Is the legacy interface documented?"],
                confidence="low",
                reasoning="bracket",
            ), {}
        raise AssertionError(f"unexpected response model {response_model}")


@pytest.fixture
def offline(monkeypatch):
    settings = SimpleNamespace(
        GRAPH_GENERATION_MODEL="test-model",
        SUPERVISOR_DIVERGENCE_PENALTY=0.4,
        SUPERVISOR_MAX_STEPS=8,
        SUPERVISOR_ROUTER_MODEL="test-router",
        GRAPH_HITL_ENABLED=False,
        SUPERVISOR_CONFIDENCE_THRESHOLD=0.6,
        SUPERVISOR_MIN_GROUNDED_RATIO=0.5,
    )
    for module in (competition, agents, supervisor_module, gate_module):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    for module in (competition, agents, supervisor_module):
        monkeypatch.setattr(
            module.logfire, "span", lambda *_a, **_k: nullcontext()
        )

    def install(wrapper: _FakeWrapper) -> _FakeWrapper:
        monkeypatch.setattr("app.dependencies.get_llm_wrapper", lambda: wrapper)
        return wrapper

    return install


def test_divergence_is_pure_arithmetic():
    divergence = competition.compute_divergence(
        [{"total_engineer_days": 100}, {"total_engineer_days": 300}]
    )

    assert divergence == {
        "low": 100,
        "high": 300,
        "spread": 200,
        "ratio": 1.0,
        "level": "high",
    }
    assert competition.compute_divergence(
        [{"total_engineer_days": 100}, {"total_engineer_days": 110}]
    )["level"] == "low"
    assert competition.compute_divergence([{"total_engineer_days": 50}])["spread"] == 0


def test_subgraph_runs_both_stances_and_synthesizes_a_range(offline):
    wrapper = offline(_FakeWrapper(conservative=300, aggressive=100))

    result = anyio.run(competition.COMPETITION_GRAPH.ainvoke, {"brief": "evidence"})

    assert sorted(p["stance"] for p in result["proposals"]) == [
        "aggressive",
        "conservative",
    ]
    assert result["divergence"]["ratio"] == 1.0
    assert (result["synthesis"]["low"], result["synthesis"]["high"]) == (100, 300)
    estimator_calls = [c for c in wrapper.calls if c["model"] is EstimateProposal]
    assert all(c["user"] == "evidence" for c in estimator_calls)
    synth_call = next(c for c in wrapper.calls if c["model"] is SynthesizedEstimate)
    assert "DO NOT AVERAGE" in synth_call["system"]
    assert "ratio = 1.0" in synth_call["user"]


def test_divergence_penalty_only_applies_with_a_competition(offline):
    assert agents._apply_divergence_penalty(0.9, None) == 0.9
    assert agents._apply_divergence_penalty(0.9, {"ratio": 0.5}) == pytest.approx(0.7)
    assert agents._apply_divergence_penalty(0.9, {"ratio": 3.0}) == pytest.approx(0.5)


def _stub_workers(monkeypatch):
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

    async def base_estimate(_state):
        return {
            "estimate": {
                "components": [{"name": "Portal", "engineer_days": 10}],
                "total_engineer_days": 10,
                "confidence": "high",
            },
            "component_anchors": [],
        }

    monkeypatch.setitem(supervisor_build.AGENT_NODES, "requirements_extractor", extract)
    monkeypatch.setitem(supervisor_build.AGENT_NODES, "budget_searcher", search)
    monkeypatch.setitem(supervisor_build.AGENT_NODES, "estimate_generator", base_estimate)
    monkeypatch.setattr(agents, "estimate_generator", base_estimate)


_ROUTES = [
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "finish",
]


def test_wide_divergence_alone_trips_the_human_gate(offline, monkeypatch):
    _stub_workers(monkeypatch)
    offline(_FakeWrapper(conservative=300, aggressive=100, routes=_ROUTES))

    graph = supervisor_build.build_supervisor_graph(MemorySaver(), competitive=True)
    paused = anyio.run(
        graph.ainvoke,
        {"transcript": "x" * 100, "estimation_id": "compete"},
        {"configurable": {"thread_id": "s14:compete"}},
    )

    # Fully grounded "high" estimate scores 0.9; divergence ratio 1.0 costs 0.4.
    assert paused["confidence"] == pytest.approx(0.5)
    assert paused["__interrupt__"][0].value["gate"] == "low_confidence_review"
    assert paused["estimate"]["range"] == {"low": 100, "high": 300}
    assert paused["estimate"]["open_questions"]
    actions = {row["action"] for row in paused["agent_contributions"]}
    assert {
        "competition_conservative",
        "competition_aggressive",
        "competition_synthesis",
    } <= actions


def test_reference_graph_is_unchanged_without_competition(offline, monkeypatch):
    _stub_workers(monkeypatch)
    offline(_FakeWrapper(conservative=300, aggressive=100, routes=_ROUTES))

    graph = supervisor_build.build_supervisor_graph(MemorySaver())
    result = anyio.run(
        graph.ainvoke,
        {"transcript": "x" * 100, "estimation_id": "baseline"},
        {"configurable": {"thread_id": "s14:baseline"}},
    )

    assert result["confidence"] == pytest.approx(0.9)
    assert "__interrupt__" not in result
    assert "divergence" not in result
