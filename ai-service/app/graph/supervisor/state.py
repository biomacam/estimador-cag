"""Supervisor-specific state layered on the existing estimation graph state."""

from __future__ import annotations

from collections.abc import Callable
from typing import Annotated, Any

from typing_extensions import TypedDict

from app.graph.state import EstimationState


class AgentContribution(TypedDict, total=False):
    step: int
    agent: str
    action: str
    tool: str | None
    outcome: str
    summary: str
    args_digest: str | None
    duration_ms: int | None


class RoutingRecord(TypedDict, total=False):
    step: int
    next_agent: str
    reason: str
    source: str
    decision_confidence: float | None


def _keyed_append(
    existing: list[dict] | None,
    new: list[dict] | None,
    *,
    key: Callable[[dict], tuple],
) -> list[dict]:
    merged: dict[tuple, dict] = {}
    for item in list(existing or []) + list(new or []):
        item_key = key(item)
        merged[item_key] = {**merged.get(item_key, {}), **item}
    return list(merged.values())


def _contribution_key(contribution: dict) -> tuple:
    return (
        contribution.get("step"),
        contribution.get("agent"),
        contribution.get("action"),
        contribution.get("args_digest"),
    )


def _routing_key(record: dict) -> tuple:
    return (record.get("step"),)


def append_contributions(
    existing: list[dict] | None, new: list[dict] | None
) -> list[dict]:
    """Merge action rows idempotently; distinct tool args remain distinct rows."""
    return _keyed_append(existing, new, key=_contribution_key)


def merge_routing_history(
    existing: list[RoutingRecord] | None, new: list[RoutingRecord] | None
) -> list[RoutingRecord]:
    """Keep one routing decision per step, including across checkpoint re-entry."""
    return _keyed_append(existing, new, key=_routing_key)


class SupervisorState(EstimationState, total=False):
    """Estimation state plus routing, audit, validation and review channels."""

    supervisor_steps: int
    next_agent: str
    route_reason: str
    routing_history: Annotated[list[RoutingRecord], merge_routing_history]
    agent_contributions: Annotated[list[AgentContribution], append_contributions]
    component_anchors: list[dict]
    # Competition pattern (only set when SUPERVISOR_COMPETITION_ENABLED).
    proposals: list[dict]
    divergence: dict | None
    synthesis: dict | None
    # Sandboxed persistence (only set when SUPERVISOR_PERSISTENCE_ENABLED).
    persist_requested: bool | None
    saved: dict | None
    validation: dict | None
    confidence: float | None
    out_of_range: bool | None
    grounded_components: int | None
    needs_human_review: bool | None
    review_reasons: list[str]
    human_decision: dict | None


def privilege_violations(state: dict[str, Any]) -> list[dict]:
    """Return denied actions as a read model of the agent audit trail."""
    return [
        row
        for row in (state.get("agent_contributions") or [])
        if row.get("outcome") == "denied"
    ]
