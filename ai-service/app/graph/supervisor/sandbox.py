"""Sandboxing hardening for agent actions with side effects.

``privilege.py`` enforces minimum privilege over the read tools. This module adds the
containment layers that only matter once an agent can WRITE:

1. Risk-classified grants. ``TOOL_RISK`` labels every tool READ / WRITE / IRREVERSIBLE
   and ``AGENT_TOOL_GRANTS`` gives the only write tool to a dedicated
   ``persistence_agent``. ``verify_tool_grants`` runs at graph build time and fails
   startup when a grant names an unclassified or unimplemented tool.
2. Argument, tenancy and approval checks. ``guard_action`` is deterministic: allowlist,
   payload shape, the action must belong to the run in progress, and an IRREVERSIBLE
   tool needs a recorded human approval (otherwise it is deferred, never executed).
3. Audit of every intent with effects (allowed, denied and deferred) with a redacted
   argument preview and the args digest.

There is no process/OS isolation here; the write sink is injectable and side-effect
free by default.
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

import structlog

from app.config import get_settings
from app.graph.supervisor.privilege import AGENT_PRIVILEGES, _digest

log = structlog.get_logger()

SAVE_ESTIMATE_TOOL = "save_estimate"
PERSISTENCE_AGENT = "persistence_agent"


class ToolRisk(enum.StrEnum):
    READ = "read"
    WRITE = "write"
    IRREVERSIBLE = "irreversible"


TOOL_RISK: dict[str, ToolRisk] = {
    "search_budgets": ToolRisk.READ,
    "derive_task_hours": ToolRisk.READ,
    "validate_estimate": ToolRisk.READ,
    SAVE_ESTIMATE_TOOL: ToolRisk.IRREVERSIBLE,
}

# Tools with an implementation: the read tools behind ``dispatch_hours_tool`` plus the
# guarded write executed by ``execute_guarded``.
IMPLEMENTED_TOOLS: frozenset[str] = frozenset(
    {"search_budgets", "derive_task_hours", "validate_estimate", SAVE_ESTIMATE_TOOL}
)

# The read agents never get the write tool: it lives in its own agent's row.
AGENT_TOOL_GRANTS: dict[str, frozenset[str]] = {
    **AGENT_PRIVILEGES,
    PERSISTENCE_AGENT: frozenset({SAVE_ESTIMATE_TOOL}),
}

# Decisions that count as an explicit human authorisation of the current estimate.
_APPROVING_DECISIONS = frozenset({"approve", "adjust"})
_SENSITIVE_KEYS = frozenset({"transcript", "note", "content", "body", "reasoning"})


class GrantVerificationError(RuntimeError):
    """A grant references a tool with no declared risk or no implementation."""


def verify_tool_grants(known_tools: set[str] | frozenset[str] | None = None) -> None:
    """Fail fast when the grant table is inconsistent (called at graph build time)."""
    known = IMPLEMENTED_TOOLS if known_tools is None else known_tools
    for agent, tools in AGENT_TOOL_GRANTS.items():
        for tool in tools:
            if tool not in TOOL_RISK:
                raise GrantVerificationError(
                    f"agent {agent!r} is granted tool {tool!r}, which has no declared "
                    "ToolRisk"
                )
            if tool not in known:
                raise GrantVerificationError(
                    f"agent {agent!r} is granted tool {tool!r}, which is not "
                    f"implemented ({sorted(known)})"
                )


@dataclass(frozen=True)
class ActionRequest:
    agent: str
    tool: str
    args: dict[str, Any]
    estimation_id: str | None
    step: int


@dataclass(frozen=True)
class GuardDecision:
    allowed: bool
    requires_human_approval: bool = False
    reason: str = ""
    risk: ToolRisk | None = None
    redacted_args: dict[str, Any] = field(default_factory=dict)


def _redact(args: dict[str, Any]) -> dict[str, Any]:
    redacted: dict[str, Any] = {}
    for key, value in args.items():
        if key in _SENSITIVE_KEYS:
            redacted[key] = "<redacted>"
        elif isinstance(value, str) and len(value) > 80:
            redacted[key] = value[:77] + "..."
        else:
            redacted[key] = value
    return redacted


def human_approved(state: dict[str, Any]) -> bool:
    decision = state.get("human_decision") or {}
    return decision.get("decision") in _APPROVING_DECISIONS


def guard_action(req: ActionRequest, state: dict[str, Any]) -> GuardDecision:
    """Privilege, arguments, tenancy and irreversibility checks — pure and ordered."""
    redacted = _redact(req.args if isinstance(req.args, dict) else {})
    risk = TOOL_RISK.get(req.tool)

    def deny(reason: str) -> GuardDecision:
        return GuardDecision(
            allowed=False, reason=reason, risk=risk, redacted_args=redacted
        )

    granted = AGENT_TOOL_GRANTS.get(req.agent, frozenset())
    if req.tool not in granted:
        return deny(
            f"agent {req.agent!r} is not granted tool {req.tool!r} "
            f"(granted: {sorted(granted) or 'none'})"
        )
    if risk is None:
        return deny(f"tool {req.tool!r} has no declared risk")
    if not isinstance(req.args, dict):
        return deny("arguments must be an object")

    run_id = state.get("estimation_id")
    if req.estimation_id != run_id:
        return deny(
            f"action estimation_id {req.estimation_id!r} does not match the current "
            f"run {run_id!r}"
        )
    args_id = req.args.get("estimation_id")
    if args_id is not None and args_id != run_id:
        return deny(
            f"argument estimation_id {args_id!r} does not match the current run "
            f"{run_id!r}"
        )

    if req.tool == SAVE_ESTIMATE_TOOL:
        estimate = req.args.get("estimate")
        if not isinstance(estimate, dict) or not estimate:
            return deny("save_estimate requires a non-empty 'estimate' object")
        if state.get("status") == "rejected":
            return deny("a rejected estimate can never be persisted")

    if risk is ToolRisk.IRREVERSIBLE and not human_approved(state):
        return GuardDecision(
            allowed=True,
            requires_human_approval=True,
            reason="irreversible action requires a human approval at the review gate",
            risk=risk,
            redacted_args=redacted,
        )
    return GuardDecision(allowed=True, reason="ok", risk=risk, redacted_args=redacted)


SaveSink = Callable[[str | None, dict[str, Any]], dict[str, Any]]

# In-process record of what the default sink "would have persisted" (demo/tests).
PERSISTED: dict[str, dict[str, Any]] = {}


def _default_sink(estimation_id: str | None, estimate: dict[str, Any]) -> dict[str, Any]:
    PERSISTED[estimation_id or "?"] = {
        "estimation_id": estimation_id,
        "estimate": estimate,
    }
    log.info(
        "persistence_would_write",
        estimation_id=estimation_id,
        total_engineer_days=estimate.get("total_engineer_days"),
    )
    return {"ok": True, "stored": True, "summary": "estimate persisted"}


async def execute_guarded(
    req: ActionRequest,
    state: dict[str, Any],
    *,
    sink: SaveSink | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Guard, execute when cleared, and audit; returns ``(result, contribution)``."""
    started = perf_counter()
    digest = _digest(req.args if isinstance(req.args, dict) else {})
    decision = guard_action(req, state)
    preview = str(decision.redacted_args)[
        : get_settings().SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS
    ]
    audit = {
        "estimation_id": req.estimation_id,
        "step": req.step,
        "agent": req.agent,
        "tool": req.tool,
        "action": f"tool:{req.tool}",
        "risk": str(decision.risk),
        "args_digest": digest,
        "args_preview": preview,
    }

    def contribution(outcome: str, summary: str) -> dict[str, Any]:
        return {
            "step": req.step,
            "agent": req.agent,
            "action": f"tool:{req.tool}",
            "tool": req.tool,
            "outcome": outcome,
            "summary": summary[:200],
            "args_digest": digest,
            "duration_ms": int((perf_counter() - started) * 1000),
        }

    if not decision.allowed:
        log.error("agent_privilege_denied", **audit, reason=decision.reason)
        log.error("agent_action", **audit, outcome="denied", reason=decision.reason)
        return (
            {"ok": False, "error": "denied", "summary": decision.reason},
            contribution("denied", decision.reason),
        )

    if decision.requires_human_approval:
        log.warning("agent_action_deferred", **audit, reason=decision.reason)
        return (
            {
                "ok": False,
                "error": "awaiting_human_approval",
                "summary": decision.reason,
            },
            contribution("deferred", decision.reason),
        )

    try:
        if req.tool != SAVE_ESTIMATE_TOOL:
            raise ValueError(
                f"{req.tool!r} is not a write tool; read tools use guarded_dispatch"
            )
        result = (sink or _default_sink)(req.estimation_id, req.args["estimate"])
        outcome = "ok"
        summary = "estimate persisted (guarded, human-authorised)"
    except Exception as exc:  # noqa: BLE001 — a failed write must not kill the graph.
        result = {"ok": False, "error": type(exc).__name__, "summary": str(exc)[:200]}
        outcome, summary = "error", str(exc)[:200]

    log.info("agent_action", **audit, outcome=outcome, result_summary=summary)
    return result, contribution(outcome, summary)
