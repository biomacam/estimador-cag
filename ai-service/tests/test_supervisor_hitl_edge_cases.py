"""HITL flow over edge-case transcripts, tested by invariant rather than by path.

Unlike the other supervisor tests, the four REAL specialists run here
(requirements_extractor, budget_searcher, estimate_generator, coherence_validator).
Only the seams are doubled: the LLM (scripted per scenario, and checked to receive the
transcript file) and the retrieval backend (fixed historical hours). The review signals
are therefore computed by the production validator and gate, not injected.

Fixtures live in ``exercises/session-14/edge_cases/``; the same files drive the live
runner against the real model and corpus.
"""

from __future__ import annotations

from pathlib import Path

import anyio
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.config import get_settings
from app.graph import nodes
from app.graph.schemas import (
    ComponentClassification,
    ComponentEstimate,
    ComponentModel,
    ConsolidatedEstimate,
    RequirementsExtraction,
)
from app.graph.supervisor import agents, gate, privilege
from app.graph.supervisor import supervisor as supervisor_module
from app.graph.supervisor.build import build_supervisor_graph
from app.graph.supervisor.schemas import SupervisorDecision
from app.graph.supervisor.state import privilege_violations
from app.graph.supervisor.supervisor import _ORDER

EDGE_DIR = Path(__file__).resolve().parents[1] / "exercises" / "session-14" / "edge_cases"

LOW_CONFIDENCE = "below the"
OUT_OF_RANGE = "outside the plausible range"
NO_PRECEDENT = "have any precedent"

# Historical hours per component name (what the retrieval backend returns).
_HISTORY = {
    "Backend API": [80.0, 96.0],
    "Web app": [120.0, 136.0],
}

# scenario -> (components [(name, category)], {name: engineer_days}, model confidence,
#              expected review-reason substrings; empty means no pause)
SCENARIOS: dict[str, tuple[list[tuple[str, str]], dict[str, int], str, set[str]]] = {
    "low_confidence": (
        [("Backend API", "backend"), ("Web app", "frontend")],
        {"Backend API": 11, "Web app": 16},
        "low",
        {LOW_CONFIDENCE},
    ),
    "out_of_historical_range": (
        [("Backend API", "backend"), ("Web app", "frontend")],
        {"Backend API": 300, "Web app": 16},
        "high",
        {OUT_OF_RANGE},
    ),
    "no_precedent": (
        [
            ("Orchestration service", "backend"),
            ("Acquisition driver", "specialized"),
            ("Calibration library integration", "integration"),
        ],
        {
            "Orchestration service": 40,
            "Acquisition driver": 60,
            "Calibration library integration": 30,
        },
        "medium",
        {LOW_CONFIDENCE, NO_PRECEDENT},
    ),
    "mixed_signals": (
        [
            ("Backend API", "backend"),
            ("Mainframe bridge", "integration"),
            ("Biometric login", "specialized"),
        ],
        {"Backend API": 300, "Mainframe bridge": 80, "Biometric login": 50},
        "high",
        {LOW_CONFIDENCE, OUT_OF_RANGE, NO_PRECEDENT},
    ),
    "happy_path": (
        [("Backend API", "backend"), ("Web app", "frontend")],
        {"Backend API": 11, "Web app": 16},
        "high",
        set(),
    ),
}
PAUSING = [name for name, scenario in SCENARIOS.items() if scenario[3]]
ROUTE = [*_ORDER, "finish"]


class ScenarioLlm:
    """Scripted structured outputs for one scenario; records what the model received."""

    def __init__(self, scenario: str):
        self.components, self.days, self.confidence, _ = SCENARIOS[scenario]
        self.routes = iter(ROUTE)
        self.extraction_inputs: list[str] = []

    def complete_structured(self, *, response_model, user_message="", **_kwargs):
        if response_model is SupervisorDecision:
            return SupervisorDecision(next_agent=next(self.routes), reason="scripted"), {}
        if response_model is RequirementsExtraction:
            self.extraction_inputs.append(user_message)
            return RequirementsExtraction(
                requirements=[name for name, _ in self.components]
            ), {}
        if response_model is ComponentClassification:
            return ComponentClassification(
                components=[
                    ComponentModel(name=name, category=category)
                    for name, category in self.components
                ]
            ), {}
        if response_model is ConsolidatedEstimate:
            return ConsolidatedEstimate(
                components=[
                    ComponentEstimate(name=name, engineer_days=days, rationale="scripted")
                    for name, days in self.days.items()
                ],
                total_engineer_days=sum(self.days.values()),
                confidence=self.confidence,
                reasoning="scripted",
            ), {}
        raise AssertionError(f"unexpected structured call: {response_model}")


def _backend_factory(*_args, **_kwargs):
    async def backend(query: str, sectors: list[str] | None) -> list[dict]:
        name = query.split(" (")[0]
        return [
            {"budget_id": f"B-{name}-{i}", "estimated_hours": hours, "distance": 0.1}
            for i, hours in enumerate(_HISTORY.get(name, []))
        ]

    return backend


@pytest.fixture
def settings(monkeypatch):
    """Pin the gate thresholds so a local .env cannot change the expected signals."""
    pinned = get_settings().model_copy(
        update={
            "SUPERVISOR_CONFIDENCE_THRESHOLD": 0.6,
            "SUPERVISOR_MIN_GROUNDED_RATIO": 0.5,
            "SUPERVISOR_MAX_STEPS": 8,
            "SUPERVISOR_PRIVILEGE_STRICT": False,
        }
    )
    for module in (supervisor_module, gate, agents, nodes, privilege):
        monkeypatch.setattr(module, "get_settings", lambda: pinned)
    return pinned


@pytest.fixture
def run(monkeypatch, settings):
    """Run one scenario to its first stop; returns (graph, config, llm, saver)."""

    def _run(scenario: str, *, saver=None):
        llm = ScenarioLlm(scenario)
        monkeypatch.setattr("app.dependencies.get_llm_wrapper", lambda: llm)
        monkeypatch.setattr(agents, "make_retrieval_backend", _backend_factory)
        saver = saver or MemorySaver()
        graph = build_supervisor_graph(saver)
        config = {"configurable": {"thread_id": f"s14:edge-{scenario}"}}
        transcript = (EDGE_DIR / f"{scenario}.txt").read_text(encoding="utf-8")
        anyio.run(
            graph.ainvoke,
            {"transcript": transcript, "estimation_id": f"edge-{scenario}"},
            config,
        )
        return graph, config, llm, saver

    return _run


def _reasons_hit(reasons: list[str]) -> set[str]:
    return {
        needle
        for needle in (LOW_CONFIDENCE, OUT_OF_RANGE, NO_PRECEDENT)
        if any(needle in reason for reason in reasons)
    }


@pytest.mark.parametrize("scenario", PAUSING)
def test_each_edge_case_pauses_for_exactly_its_signals(run, scenario):
    graph, config, llm, _ = run(scenario)
    snapshot = anyio.run(graph.aget_state, config)

    assert snapshot.next == ("human_review_gate",)
    payload = snapshot.interrupts[0].value
    assert payload["gate"] == "low_confidence_review"
    assert _reasons_hit(payload["reasons"]) == SCENARIOS[scenario][3]
    assert len(payload["reasons"]) == len(SCENARIOS[scenario][3])
    assert payload["estimate"]["total_engineer_days"] == sum(
        SCENARIOS[scenario][1].values()
    )
    # The fixture file, not a placeholder, is what reached the extraction model.
    first_line = (EDGE_DIR / f"{scenario}.txt").read_text(encoding="utf-8").splitlines()[0]
    assert first_line in llm.extraction_inputs[0]


def test_happy_path_control_completes_without_review(run):
    graph, config, _, _ = run("happy_path")
    snapshot = anyio.run(graph.aget_state, config)

    assert snapshot.next == ()
    assert snapshot.values["status"] == "validated"
    assert snapshot.values["needs_human_review"] is False
    assert snapshot.values["review_reasons"] == []
    assert snapshot.values["confidence"] >= 0.6


def test_pause_survives_a_fresh_graph_on_the_same_checkpointer(run):
    _graph, config, _, saver = run("no_precedent")

    # A new compiled graph (e.g. after a process restart) reads the pause from the saver.
    restarted = build_supervisor_graph(saver)
    snapshot = anyio.run(restarted.aget_state, config)
    assert snapshot.next == ("human_review_gate",)
    assert snapshot.values["grounded_components"] == 0

    anyio.run(restarted.ainvoke, Command(resume={"decision": "approve"}), config)
    assert anyio.run(restarted.aget_state, config).values["status"] == "validated"


@pytest.mark.parametrize(
    ("decision", "status", "total"),
    [
        ({"decision": "approve", "note": "accepted as is"}, "validated", 316),
        (
            {
                "decision": "adjust",
                "estimate_overrides": {
                    "components": [
                        {"name": "Backend API", "engineer_days": 20},
                        {"name": "Web app", "engineer_days": 16},
                    ]
                },
            },
            "validated",
            36,
        ),
        ({"decision": "reject", "note": "scope unclear"}, "rejected", 316),
    ],
)
def test_each_human_decision_is_folded_into_the_final_state(run, decision, status, total):
    graph, config, _, _ = run("out_of_historical_range")

    anyio.run(graph.ainvoke, Command(resume=decision), config)
    final = anyio.run(graph.aget_state, config)

    assert final.next == ()
    assert final.values["status"] == status
    assert final.values["estimate"]["total_engineer_days"] == total
    assert final.values["human_decision"] == decision
    assert final.values["needs_human_review"] is True
    reviews = [
        row
        for row in final.values["agent_contributions"]
        if row["action"] == "review_decision"
    ]
    assert len(reviews) == 1
    assert reviews[0]["summary"].startswith(f"human {decision['decision']}")


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_route_invariants_hold_for_every_transcript(run, settings, scenario):
    graph, config, _, _ = run(scenario)
    values = anyio.run(graph.aget_state, config).values

    dispatched = [
        row["next_agent"]
        for row in values["routing_history"]
        if row["next_agent"] in _ORDER
    ]
    # Every specialist ran exactly once, in dependency order.
    assert dispatched == list(_ORDER)
    assert values["routing_history"][-1]["next_agent"] == "finish"
    assert values["supervisor_steps"] <= settings.SUPERVISOR_MAX_STEPS
    assert privilege_violations(values) == []


def test_second_resume_on_a_finished_run_does_not_change_it(run):
    graph, config, _, _ = run("low_confidence")
    anyio.run(graph.ainvoke, Command(resume={"decision": "approve"}), config)
    finished = anyio.run(graph.aget_state, config).values

    anyio.run(graph.ainvoke, Command(resume={"decision": "reject"}), config)
    after = anyio.run(graph.aget_state, config)

    assert after.next == ()
    assert after.values["status"] == "validated"
    assert after.values["estimate"] == finished["estimate"]
    assert after.values["human_decision"] == {"decision": "approve"}
    assert after.values["agent_contributions"] == finished["agent_contributions"]
