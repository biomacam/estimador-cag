"""Signal-based human review gate for estimates that need intervention."""

from __future__ import annotations

import logfire
import structlog
from langgraph.types import interrupt

from app.config import Settings, get_settings
from app.graph.supervisor.state import SupervisorState

log = structlog.get_logger()


def review_reasons(
    state: SupervisorState, settings: Settings | None = None
) -> list[str]:
    """Return deterministic reasons to pause; an empty list means no review."""
    settings = settings or get_settings()
    reasons: list[str] = []
    confidence = state.get("confidence")
    if confidence is not None and confidence < settings.SUPERVISOR_CONFIDENCE_THRESHOLD:
        reasons.append(
            f"confidence {confidence:.2f} is below the "
            f"{settings.SUPERVISOR_CONFIDENCE_THRESHOLD:.2f} threshold"
        )
    if state.get("out_of_range"):
        reasons.append(
            "at least one component falls outside the plausible range implied by "
            "historical references"
        )
    total = len(state.get("components") or [])
    grounded = state.get("grounded_components") or 0
    if total and grounded / total < settings.SUPERVISOR_MIN_GROUNDED_RATIO:
        reasons.append(
            f"only {grounded}/{total} components have any precedent in historical budgets"
        )
    if state.get("persist_requested"):
        reasons.append(
            "an irreversible save_estimate is queued; the human review authorises the write"
        )
    return reasons


def needs_human_review(
    state: SupervisorState, settings: Settings | None = None
) -> bool:
    return bool(review_reasons(state, settings))


def _apply_decision(state: SupervisorState, decision: dict) -> tuple[dict, str]:
    estimate = dict(state.get("estimate") or {})
    action = decision.get("decision") or "approve"
    if action == "reject":
        return estimate, "rejected"
    if action == "adjust":
        overrides = decision.get("estimate_overrides") or {}
        estimate = {**estimate, **overrides}
        components = estimate.get("components") or []
        if components:
            estimate["total_engineer_days"] = sum(
                int(component.get("engineer_days") or 0) for component in components
            )
    return estimate, "validated"


async def human_review_gate(state: SupervisorState) -> dict:
    """Interrupt first when any review condition holds, then fold the decision."""
    reasons = review_reasons(state)
    if not reasons:
        with logfire.span("gate: human_review (auto-approved)"):
            log.info(
                "human_review_gate_skipped",
                confidence=state.get("confidence"),
                status=state.get("status"),
            )
            return {"needs_human_review": False, "review_reasons": []}

    settings = get_settings()
    decision = interrupt(
        {
            "gate": "low_confidence_review",
            "estimation_id": state.get("estimation_id"),
            "reasons": reasons,
            "confidence": state.get("confidence"),
            "threshold": settings.SUPERVISOR_CONFIDENCE_THRESHOLD,
            "estimate": state.get("estimate"),
            "validation": state.get("validation"),
            "routing_history": state.get("routing_history") or [],
        }
    )

    with logfire.span("gate: human_review"):
        decision = decision or {}
        estimate, status = _apply_decision(state, decision)
        action = decision.get("decision") or "approve"
        log.info(
            "human_review_gate_resumed",
            action=action,
            status=status,
            reasons=len(reasons),
        )
        return {
            "estimate": estimate,
            "status": status,
            "human_decision": decision,
            "needs_human_review": True,
            "review_reasons": reasons,
            "agent_contributions": [
                {
                    "step": int(state.get("supervisor_steps") or 0),
                    "agent": "human",
                    "action": "review_decision",
                    "tool": None,
                    "outcome": "ok",
                    "summary": f"human {action}: {decision.get('note') or '—'}",
                    "args_digest": None,
                    "duration_ms": None,
                }
            ],
        }
