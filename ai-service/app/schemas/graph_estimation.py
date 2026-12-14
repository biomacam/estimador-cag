"""Public contract for ``POST /v1/estimate/graph``.

Transcript in, structured estimate + ``status`` out — the LangGraph machinery
underneath is invisible to callers. Separate from the node-internal LLM models in
``app/graph/schemas.py``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.graph.state import BudgetMatch, Component


class GraphEstimateRequest(BaseModel):
    """Payload for ``POST /v1/estimate/graph``."""

    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(
        default=None,
        max_length=128,
        description="Checkpointer thread_id; a fresh UUID when omitted.",
    )


class PendingGate(BaseModel):
    """The human gate a paused run is waiting on (``GRAPH_HITL_ENABLED``)."""

    gate: str = Field(description='Gate name, e.g. "validation_review".')
    estimation_id: str
    payload: dict = Field(
        default_factory=dict,
        description="What the reviewer needs: the estimate, its issues and the matches.",
    )


class GraphResumeRequest(BaseModel):
    """Human decision for ``POST /v1/estimate/graph/{estimation_id}/resume``."""

    validated: bool = Field(description="True accepts the (edited) estimate as validated.")
    estimate_overrides: dict | None = Field(
        default=None,
        description="Fields of the estimate the reviewer edited, shallow-merged over it. "
        "Overriding `components` re-derives `total_engineer_days` unless it is given.",
    )
    comment: str | None = Field(default=None, max_length=2_000)


class GraphEstimateResponse(BaseModel):
    """The graph's terminal (or paused) state, surfaced as the endpoint response.

    ``estimate`` (a ``ConsolidatedEstimate`` dump) and ``status`` are what callers
    act on; the remaining fields expose the intermediate artifacts for debugging.
    ``state`` is ``"paused"`` while the run waits at a human gate (``pending_gate``
    says which); without ``GRAPH_HITL_ENABLED`` it is always ``"completed"``.
    """

    estimation_id: str
    state: Literal["completed", "paused"] = "completed"
    pending_gate: PendingGate | None = None
    status: str = Field(description='"validated" or "needs_review".')
    estimate: dict | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    budget_matches: list[BudgetMatch] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    review_decision: dict | None = None
