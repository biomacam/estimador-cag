"""Tests for the two-phase agent conductor (app.services.agent_estimation).

Network-free: the agent entrypoints and the deterministic ``estimate_all`` are
stubbed, so the focus is the conductor's own logic — the structure→Estimate
mapping, the flagging rules and the HYBRID merge.
"""

from __future__ import annotations

import asyncio

import app.services.agent_estimation as conductor
from app.agentic.agent_schemas import (
    AgentModuleNode,
    AgentStep,
    AgentStructure,
    AgentTaskDerivation,
    AgentTaskHoursRun,
    AgentTaskNode,
    AgentTrace,
)
from app.rag.schemas import (
    EstimationQuery,
    HourRange,
    TaskHoursEstimate,
    TaskHoursModuleInput,
    TaskHoursResult,
    TaskHoursTaskInput,
)


def _structure(**overrides) -> AgentStructure:
    values = {
        "modules": [
            AgentModuleNode(
                name="Auth",
                description="Access",
                tasks=[AgentTaskNode(name="OAuth backend", description="JWT")],
            )
        ],
        "confidence": "high",
        "reasoning": "Standard.",
    }
    return AgentStructure(**{**values, **overrides})


# --- phase 1 --------------------------------------------------------------- #
def test_propose_structure_returns_ungrounded_hourless_estimate(monkeypatch):
    seen = {}

    async def fake_structure_agent(brief, **kwargs):
        seen["brief"] = brief
        return _structure(), AgentTrace(
            steps=[
                AgentStep(
                    step=1, tool="propose_structure", tool_args={}, observation="ok"
                )
            ]
        )

    monkeypatch.setattr(conductor, "run_structure_agent", fake_structure_agent)
    result = asyncio.run(
        conductor.agent_propose_structure(
            EstimationQuery(function="Fintech onboarding app", sector="finance"),
            client=object(),
            model="gpt-5-mini",
        )
    )

    assert "Fintech onboarding app" in seen["brief"]
    task = result.estimate.modules[0].tasks[0]
    assert (task.engineer_days, task.grounded, task.sources) == (None, False, [])
    assert result.estimate.confidence == "high"
    assert result.coherent is True
    assert result.citation_report.insufficient_lines == 1
    assert result.citation_report.dangling_citations == []
    assert result.agent_trace.steps[0].tool == "propose_structure"


def test_empty_structure_becomes_coherent_insufficient_estimate():
    estimate = conductor._structure_to_estimate(
        _structure(modules=[], confidence="low", reasoning="Too vague.")
    )

    assert estimate.confidence == "insufficient"
    assert estimate.modules == []
    assert estimate.insufficient_context_explanation == "Too vague."


# --- phase 2 --------------------------------------------------------------- #
def _modules():
    return [
        TaskHoursModuleInput(
            name="Auth",
            tasks=[
                TaskHoursTaskInput(name="OAuth backend"),
                TaskHoursTaskInput(name="RBAC", description="roles"),
            ],
        )
    ]


def _patch(monkeypatch, base: TaskHoursResult, run: AgentTaskHoursRun | None = None):
    calls: dict = {"flagged": None}

    async def fake_estimate_all(modules, *, top_k=None, distance_threshold=None):
        return base

    async def fake_recovery(flagged, **kwargs):
        calls["flagged"] = flagged
        return run

    monkeypatch.setattr(conductor, "estimate_all", fake_estimate_all)
    monkeypatch.setattr(conductor, "run_task_hours_recovery_agent", fake_recovery)
    return calls


_CLIENT = object()


def _hours(modules=None, client=_CLIENT):
    return asyncio.run(
        conductor.agent_estimate_task_hours(
            modules or _modules(), client=client, model="m"
        )
    )


def test_flag_reasons_cover_no_match_contradiction_and_low_reliability():
    def est(**kw):
        return TaskHoursEstimate(module="M", task="T", **kw)

    assert "no historical analog" in conductor._flag_reason(est(has_match=False))
    assert "contradict" in conductor._flag_reason(
        est(
            has_match=True,
            estimated_hours=60,
            reliability=0.9,
            hours_range=HourRange(low=40, high=90, reason="r"),
        )
    )
    assert "low reliability" in conductor._flag_reason(
        est(has_match=True, estimated_hours=60, reliability=0.2)
    )
    assert (
        conductor._flag_reason(est(has_match=True, estimated_hours=60, reliability=0.8))
        is None
    )


def test_hybrid_recovers_only_flagged_and_merges(monkeypatch):
    base = TaskHoursResult(
        tasks=[
            TaskHoursEstimate(
                module="Auth",
                task="OAuth backend",
                estimated_hours=120,
                reliability=0.8,
                has_match=True,
            ),
            TaskHoursEstimate(module="Auth", task="RBAC", has_match=False),
        ]
    )
    run = AgentTaskHoursRun(
        derivations=[
            AgentTaskDerivation(
                module="Auth",
                task="RBAC",
                estimated_hours=64,
                reliability=0.55,
                has_match=True,
            )
        ],
        trace=AgentTrace(
            steps=[
                AgentStep(
                    step=1, tool="search_budgets", tool_args={}, observation="found"
                )
            ]
        ),
        iterations=3,
    )
    calls = _patch(monkeypatch, base, run)

    result = _hours()

    assert [(t.module, t.task, t.description) for t in calls["flagged"]] == [
        ("Auth", "RBAC", "roles")
    ]
    by_task = {t.task: t for t in result.tasks}
    assert by_task["OAuth backend"].estimated_hours == 120
    assert (by_task["RBAC"].estimated_hours, by_task["RBAC"].has_match) == (64, True)
    assert result.agent_trace.steps


def test_recovered_point_estimate_drops_stale_range(monkeypatch):
    base = TaskHoursResult(
        tasks=[
            TaskHoursEstimate(
                module="Auth",
                task="RBAC",
                estimated_hours=65,
                reliability=0.6,
                has_match=True,
                hours_range=HourRange(low=40, high=90, reason="disagree"),
            )
        ]
    )
    run = AgentTaskHoursRun(
        derivations=[
            AgentTaskDerivation(
                module="Auth",
                task="RBAC",
                estimated_hours=50,
                reliability=0.7,
                has_match=True,
            )
        ],
        trace=AgentTrace(),
        iterations=2,
    )
    _patch(monkeypatch, base, run)

    rbac = _hours().tasks[0]

    assert rbac.estimated_hours == 50
    assert rbac.hours_range is None


def test_hybrid_skips_agent_when_nothing_flagged_or_no_client(monkeypatch):
    grounded = TaskHoursResult(
        tasks=[
            TaskHoursEstimate(
                module="Auth",
                task="OAuth backend",
                estimated_hours=120,
                reliability=0.9,
                has_match=True,
            )
        ]
    )
    calls = _patch(monkeypatch, grounded)
    result = _hours()
    assert calls["flagged"] is None
    assert result.agent_trace.steps == []

    ungrounded = TaskHoursResult(
        tasks=[TaskHoursEstimate(module="Auth", task="RBAC", has_match=False)]
    )
    calls = _patch(monkeypatch, ungrounded)
    result = _hours(client=None)
    assert calls["flagged"] is None
    assert result.tasks[0].has_match is False


def test_hybrid_keeps_deterministic_when_agent_finds_nothing(monkeypatch):
    base = TaskHoursResult(
        tasks=[TaskHoursEstimate(module="Auth", task="RBAC", has_match=False)]
    )
    run = AgentTaskHoursRun(
        derivations=[AgentTaskDerivation(module="Auth", task="RBAC", has_match=False)],
        trace=AgentTrace(),
        iterations=2,
    )
    _patch(monkeypatch, base, run)

    rbac = _hours().tasks[0]

    assert rbac.has_match is False
    assert rbac.estimated_hours is None
