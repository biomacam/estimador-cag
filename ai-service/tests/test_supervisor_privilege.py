"""Network-free tests for per-agent tool permissions and audit rows."""

from __future__ import annotations

import anyio
from structlog.testing import capture_logs

from app.graph.supervisor import privilege
from app.graph.supervisor.privilege import (
    AGENT_PRIVILEGES,
    CALCULATE_TOOL,
    PrivilegeViolation,
    guarded_dispatch,
)
from app.graph.supervisor.state import append_contributions


def _settings(strict: bool = False):
    return type(
        "Settings",
        (),
        {
            "SUPERVISOR_PRIVILEGE_STRICT": strict,
            "SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS": 200,
        },
    )()


def test_agent_tool_allowlists_are_minimal():
    assert AGENT_PRIVILEGES["requirements_extractor"] == frozenset()
    assert AGENT_PRIVILEGES["supervisor"] == frozenset()
    assert AGENT_PRIVILEGES["budget_searcher"] == frozenset({"search_budgets"})
    assert AGENT_PRIVILEGES["estimate_generator"] == frozenset({CALCULATE_TOOL})
    assert AGENT_PRIVILEGES["coherence_validator"] == frozenset(
        {"validate_estimate"}
    )
    assert all(len(tools) <= 1 for tools in AGENT_PRIVILEGES.values())


def test_denied_tool_never_reaches_dispatch_and_is_audited(monkeypatch):
    calls = []

    async def dispatch(*args, **kwargs):
        calls.append(args)
        return {"summary": "must not run"}

    monkeypatch.setattr(privilege, "dispatch_tool", dispatch)
    monkeypatch.setattr(privilege, "get_settings", _settings)

    async def run():
        return await guarded_dispatch(
            "budget_searcher",
            "validate_estimate",
            {"components": [], "total_hours": 0},
            step=3,
            estimation_id="e1",
        )

    with capture_logs() as logs:
        result, contribution = anyio.run(run)

    assert calls == []
    assert result["error"] == "privilege_denied"
    assert contribution["outcome"] == "denied"
    assert contribution["agent"] == "budget_searcher"
    assert any(log["event"] == "agent_privilege_denied" for log in logs)
    denied_action = next(
        log
        for log in logs
        if log["event"] == "agent_action" and log["outcome"] == "denied"
    )
    assert denied_action["agent"] == "budget_searcher"
    assert denied_action["tool"] == "validate_estimate"
    assert denied_action["args_preview"] == '{"components": [], "total_hours": 0}'
    assert "attempted tool" in denied_action["result_summary"]


def test_allowed_dispatch_logs_args_digest_and_distinguishes_calls(monkeypatch):
    async def dispatch(name, args, **kwargs):
        return {"items": [], "summary": f"{name}: {args['query']}"}

    monkeypatch.setattr(privilege, "dispatch_tool", dispatch)
    monkeypatch.setattr(privilege, "get_settings", _settings)

    async def run():
        first = await guarded_dispatch(
            "budget_searcher", "search_budgets", {"query": "API"}, step=1
        )
        second = await guarded_dispatch(
            "budget_searcher", "search_budgets", {"query": "mobile"}, step=1
        )
        return first, second

    with capture_logs() as logs:
        (result_a, contribution_a), (_result_b, contribution_b) = anyio.run(run)

    assert result_a["summary"] == "search_budgets: API"
    assert contribution_a["outcome"] == "ok"
    assert len(contribution_a["args_digest"]) == 12
    assert contribution_a["args_digest"] != contribution_b["args_digest"]
    action = next(
        log
        for log in logs
        if log["event"] == "agent_action"
        and log["args_preview"] == '{"query": "API"}'
    )
    assert action["agent"] == "budget_searcher"
    assert action["tool"] == "search_budgets"
    assert action["result_summary"] == "search_budgets: API"

    rows = append_contributions(None, [contribution_a, contribution_b])
    assert len(append_contributions(rows, [contribution_a, contribution_b])) == 2


def test_strict_privilege_mode_raises(monkeypatch):
    monkeypatch.setattr(privilege, "get_settings", lambda: _settings(strict=True))

    async def run():
        await guarded_dispatch(
            "requirements_extractor", "search_budgets", {"query": "API"}, step=0
        )

    try:
        anyio.run(run)
    except PrivilegeViolation as exc:
        assert exc.agent == "requirements_extractor"
    else:
        raise AssertionError("Strict privilege mode must raise PrivilegeViolation.")
