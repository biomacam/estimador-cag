"""Enforce per-agent tool allowlists and record every attempted action."""

from __future__ import annotations

import hashlib
import json
from time import perf_counter
from typing import Any

import structlog

from app.agentic.two_phase_tools import (
    ConsensusFn,
    TaskRetrievalBackend,
    dispatch_hours_tool,
)
from app.config import get_settings

log = structlog.get_logger()

CALCULATE_TOOL = "derive_task_hours"

AGENT_PRIVILEGES: dict[str, frozenset[str]] = {
    "supervisor": frozenset(),
    "requirements_extractor": frozenset(),
    "budget_searcher": frozenset({"search_budgets"}),
    "estimate_generator": frozenset({CALCULATE_TOOL}),
    "coherence_validator": frozenset({"validate_estimate"}),
}


class PrivilegeViolation(RuntimeError):
    """Raised when an agent requests a tool outside its declared allowlist."""

    def __init__(self, agent: str, tool: str, allowed: frozenset[str]) -> None:
        self.agent = agent
        self.tool = tool
        self.allowed = allowed
        super().__init__(
            f"agent {agent!r} attempted tool {tool!r}; its declared privilege is "
            f"{sorted(allowed) or 'NO tools'}"
        )


def allowed_tools(agent: str) -> frozenset[str]:
    return AGENT_PRIVILEGES.get(agent, frozenset())


def assert_allowed(agent: str, tool: str) -> None:
    allowed = allowed_tools(agent)
    if tool not in allowed:
        raise PrivilegeViolation(agent, tool, allowed)


def _digest(args: dict[str, Any]) -> str:
    canonical = json.dumps(args, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _preview(args: dict[str, Any]) -> str:
    limit = get_settings().SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS
    return json.dumps(args, sort_keys=True, default=str)[:limit]


def record_model_action(
    agent: str,
    action: str,
    *,
    step: int,
    summary: str,
    estimation_id: str | None = None,
    duration_ms: int | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    log.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        tool=None,
        action=action,
        outcome="ok",
        allowed=sorted(allowed_tools(agent)),
        model=model,
        result_summary=summary[:200],
        duration_ms=duration_ms,
    )
    return {
        "step": step,
        "agent": agent,
        "action": action,
        "tool": None,
        "outcome": "ok",
        "summary": summary[:200],
        "args_digest": None,
        "duration_ms": duration_ms,
    }


async def _unavailable_backend(
    query: str, sectors: list[str] | None
) -> list[dict[str, Any]]:
    raise RuntimeError("The search_budgets tool requires a retrieval backend.")


def _unavailable_consensus(
    neighbors: list[tuple[int, float]],
) -> tuple[int, float, float]:
    raise RuntimeError("The derive_task_hours tool requires a consensus function.")


async def dispatch_tool(
    name: str,
    raw_args: dict[str, Any],
    *,
    backend: TaskRetrievalBackend | None = None,
    consensus_fn: ConsensusFn | None = None,
) -> dict[str, Any]:
    """Single dispatcher seam; unused dependencies fail explicitly if invoked."""
    return await dispatch_hours_tool(
        name,
        raw_args,
        backend=backend or _unavailable_backend,
        consensus_fn=consensus_fn or _unavailable_consensus,
    )


async def guarded_dispatch(
    agent: str,
    tool: str,
    args: dict[str, Any],
    *,
    step: int,
    estimation_id: str | None = None,
    backend: TaskRetrievalBackend | None = None,
    consensus_fn: ConsensusFn | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Check the allowlist before dispatch, then return result and audit row."""
    started = perf_counter()
    digest = _digest(args)
    allowed = allowed_tools(agent)

    if tool not in allowed:
        violation = PrivilegeViolation(agent, tool, allowed)
        duration_ms = int((perf_counter() - started) * 1000)
        summary = str(violation)[:200]
        audit_fields = {
            "estimation_id": estimation_id,
            "step": step,
            "agent": agent,
            "tool": tool,
            "action": f"tool:{tool}",
            "outcome": "denied",
            "allowed": sorted(allowed),
            "args_digest": digest,
            "args_preview": _preview(args),
            "result_summary": summary,
            "duration_ms": duration_ms,
        }
        log.error(
            "agent_privilege_denied",
            **audit_fields,
        )
        log.error(
            "agent_action",
            **audit_fields,
        )
        contribution = {
            "step": step,
            "agent": agent,
            "action": f"tool:{tool}",
            "tool": tool,
            "outcome": "denied",
            "summary": summary,
            "args_digest": digest,
            "duration_ms": duration_ms,
        }
        if get_settings().SUPERVISOR_PRIVILEGE_STRICT:
            raise violation
        return (
            {"ok": False, "error": "privilege_denied", "summary": str(violation)},
            contribution,
        )

    try:
        result = await dispatch_tool(
            tool, args, backend=backend, consensus_fn=consensus_fn
        )
        outcome = "ok"
    except Exception as exc:  # noqa: BLE001 — errors remain explicit in the audit trail.
        result = {
            "ok": False,
            "error": type(exc).__name__,
            "summary": str(exc)[:200],
        }
        outcome = "error"

    duration_ms = int((perf_counter() - started) * 1000)
    summary = str(result.get("summary", ""))[:200]
    log.info(
        "agent_action",
        estimation_id=estimation_id,
        step=step,
        agent=agent,
        tool=tool,
        action=f"tool:{tool}",
        outcome=outcome,
        allowed=sorted(allowed),
        args_digest=digest,
        args_preview=_preview(args),
        result_summary=summary,
        duration_ms=duration_ms,
    )
    return result, {
        "step": step,
        "agent": agent,
        "action": f"tool:{tool}",
        "tool": tool,
        "outcome": outcome,
        "summary": summary,
        "args_digest": digest,
        "duration_ms": duration_ms,
    }
