"""Network-free tests for the sandboxing layer on irreversible agent actions."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace

import anyio
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from structlog.testing import capture_logs

from app.graph.supervisor import agents, sandbox
from app.graph.supervisor import build as supervisor_build
from app.graph.supervisor import gate as gate_module
from app.graph.supervisor import supervisor as supervisor_module
from app.graph.supervisor.sandbox import (
    SAVE_ESTIMATE_TOOL,
    ActionRequest,
    GrantVerificationError,
    execute_guarded,
    guard_action,
    verify_tool_grants,
)
from app.graph.supervisor.schemas import SupervisorDecision

_ESTIMATE = {"components": [{"name": "Portal", "engineer_days": 10}], "total_engineer_days": 10}


def _save(estimation_id="run-1", *, agent="persistence_agent", args_id="run-1"):
    return ActionRequest(
        agent=agent,
        tool=SAVE_ESTIMATE_TOOL,
        args={"estimation_id": args_id, "estimate": _ESTIMATE, "note": "secret"},
        estimation_id=estimation_id,
        step=5,
    )


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    monkeypatch.setattr(
        sandbox,
        "get_settings",
        lambda: SimpleNamespace(SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS=200),
    )


def test_grant_table_is_consistent_and_write_is_isolated():
    verify_tool_grants()
    writers = [
        agent
        for agent, tools in sandbox.AGENT_TOOL_GRANTS.items()
        if any(sandbox.TOOL_RISK[tool] != sandbox.ToolRisk.READ for tool in tools)
    ]
    assert writers == ["persistence_agent"]


def test_grant_to_unclassified_or_unimplemented_tool_fails_the_build(monkeypatch):
    monkeypatch.setitem(
        sandbox.AGENT_TOOL_GRANTS, "rogue", frozenset({"drop_database"})
    )
    with pytest.raises(GrantVerificationError, match="no declared ToolRisk"):
        supervisor_build.build_supervisor_graph()

    monkeypatch.setitem(sandbox.TOOL_RISK, "drop_database", sandbox.ToolRisk.WRITE)
    with pytest.raises(GrantVerificationError, match="not implemented"):
        verify_tool_grants()


@pytest.mark.parametrize(
    ("request_", "state", "reason"),
    [
        (_save(agent="budget_searcher"), {"estimation_id": "run-1"}, "not granted"),
        (_save(estimation_id="run-2"), {"estimation_id": "run-1"}, "does not match"),
        (_save(args_id="run-2"), {"estimation_id": "run-1"}, "argument estimation_id"),
        (
            _save(),
            {
                "estimation_id": "run-1",
                "status": "rejected",
                "human_decision": {"decision": "approve"},
            },
            "rejected",
        ),
    ],
)
def test_guard_denies_privilege_tenancy_and_rejected_writes(request_, state, reason):
    decision = guard_action(request_, state)

    assert not decision.allowed
    assert reason in decision.reason


def test_irreversible_write_needs_a_human_approval():
    pending = guard_action(_save(), {"estimation_id": "run-1"})
    approved = guard_action(
        _save(),
        {"estimation_id": "run-1", "human_decision": {"decision": "approve"}},
    )

    assert pending.allowed and pending.requires_human_approval
    assert approved.allowed and not approved.requires_human_approval


def test_execute_guarded_audits_denied_and_deferred_without_writing():
    writes: list[str | None] = []

    def sink(estimation_id, estimate):
        writes.append(estimation_id)
        return {"ok": True}

    with capture_logs() as logs:
        denied, denied_row = anyio.run(
            lambda: execute_guarded(
                _save(args_id="run-2"), {"estimation_id": "run-1"}, sink=sink
            )
        )
        deferred, deferred_row = anyio.run(
            lambda: execute_guarded(_save(), {"estimation_id": "run-1"}, sink=sink)
        )

    assert writes == []
    assert (denied["error"], denied_row["outcome"]) == ("denied", "denied")
    assert deferred["error"] == "awaiting_human_approval"
    assert deferred_row["outcome"] == "deferred"
    events = {entry["event"] for entry in logs}
    assert {"agent_privilege_denied", "agent_action_deferred"} <= events
    assert all("secret" not in str(entry.get("args_preview")) for entry in logs)


def test_execute_guarded_writes_through_the_sink_once_approved():
    writes: list[str | None] = []

    def sink(estimation_id, estimate):
        writes.append(estimation_id)
        return {"ok": True, "stored": True}

    result, row = anyio.run(
        lambda: execute_guarded(
            _save(),
            {"estimation_id": "run-1", "human_decision": {"decision": "approve"}},
            sink=sink,
        )
    )

    assert result["stored"] is True
    assert row["outcome"] == "ok"
    assert writes == ["run-1"]


class _Router:
    def __init__(self):
        self.routes = iter(
            [
                "requirements_extractor",
                "budget_searcher",
                "estimate_generator",
                "coherence_validator",
                "finish",
            ]
        )

    def complete_structured(self, **_kwargs):
        return SupervisorDecision(next_agent=next(self.routes), reason="scripted"), {}


def _sandboxed_graph(monkeypatch):
    settings = SimpleNamespace(
        SUPERVISOR_MAX_STEPS=8,
        SUPERVISOR_ROUTER_MODEL="test-router",
        SUPERVISOR_CONFIDENCE_THRESHOLD=0.6,
        SUPERVISOR_MIN_GROUNDED_RATIO=0.5,
    )
    for module in (supervisor_module, gate_module):
        monkeypatch.setattr(module, "get_settings", lambda: settings)
    for module in (supervisor_module, agents):
        monkeypatch.setattr(module.logfire, "span", lambda *_a, **_k: nullcontext())
    monkeypatch.setattr("app.dependencies.get_llm_wrapper", lambda: _Router())
    monkeypatch.setattr(sandbox, "PERSISTED", {})

    async def extract(_state):
        return {"components": [{"name": "Portal", "category": "frontend"}]}

    async def search(_state):
        return {"budget_matches": [{"component": "Portal", "amount": 80.0, "distance": 0.1}]}

    async def estimate(_state):
        return {"estimate": dict(_ESTIMATE)}

    async def validate(_state):
        # A confident, grounded estimate: nothing but the queued write should pause it.
        return {"status": "validated", "confidence": 0.9, "grounded_components": 1}

    for name, node in {
        "requirements_extractor": extract,
        "budget_searcher": search,
        "estimate_generator": estimate,
        "coherence_validator": validate,
    }.items():
        monkeypatch.setitem(supervisor_build.AGENT_NODES, name, node)
    return supervisor_build.build_supervisor_graph(MemorySaver(), sandboxed=True)


@pytest.mark.parametrize(
    ("decision", "saved_ok", "outcome"),
    [("approve", True, "ok"), ("reject", False, "denied")],
)
def test_queued_write_forces_the_gate_and_only_approval_persists(
    monkeypatch, decision, saved_ok, outcome
):
    graph = _sandboxed_graph(monkeypatch)
    config = {"configurable": {"thread_id": f"s14:sandbox-{decision}"}}

    paused = anyio.run(
        graph.ainvoke, {"transcript": "x" * 100, "estimation_id": "run-1"}, config
    )
    assert paused["__interrupt__"][0].value["reasons"] == [
        "an irreversible save_estimate is queued; the human review authorises the write"
    ]
    assert "saved" not in paused

    done = anyio.run(graph.ainvoke, Command(resume={"decision": decision}), config)

    assert done["saved"]["ok"] is saved_ok
    write_rows = [
        row for row in done["agent_contributions"] if row.get("tool") == SAVE_ESTIMATE_TOOL
    ]
    assert [row["outcome"] for row in write_rows] == [outcome]
    assert ("run-1" in sandbox.PERSISTED) is saved_ok
