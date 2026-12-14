"""HTTP contract for the manual supervisor estimation graph."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.graph.state import BudgetMatch, Component


class SupervisorEstimateRequest(BaseModel):
    transcript: str = Field(min_length=100, max_length=50_000)
    estimation_id: str | None = Field(default=None, max_length=128)


class SupervisorResumeRequest(BaseModel):
    decision: Literal["approve", "adjust", "reject"]
    estimate_overrides: dict | None = Field(
        default=None,
        description="Reviewer edits, merged over the estimate; used by 'adjust'.",
    )
    note: str | None = Field(default=None, max_length=2_000)


class PendingHumanReview(BaseModel):
    gate: str = "low_confidence_review"
    estimation_id: str
    reasons: list[str] = Field(default_factory=list)
    confidence: float | None = None
    threshold: float | None = None
    estimate: dict | None = None
    validation: dict | None = None


class SupervisorEstimateResponse(BaseModel):
    estimation_id: str
    state: Literal["completed", "paused"] = "completed"
    status: str = Field(
        default="needs_review",
        description="validated | needs_review | rejected | awaiting_human_review.",
    )
    pending_review: PendingHumanReview | None = None
    estimate: dict | None = None
    confidence: float | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    budget_matches: list[BudgetMatch] = Field(default_factory=list)
    validation: dict | None = None
    human_decision: dict | None = None
    errors: list[str] = Field(default_factory=list)
    routing_history: list[dict] = Field(default_factory=list)
    agent_contributions: list[dict] = Field(default_factory=list)
    privilege_violations: list[dict] = Field(default_factory=list)
    proposals: list[dict] = Field(
        default_factory=list,
        description="Conservative and aggressive proposals (competition mode only).",
    )
    divergence: dict | None = Field(
        default=None, description="Arithmetic spread between the competing totals."
    )
    synthesis: dict | None = Field(
        default=None, description="Synthesized range, driving assumptions, open questions."
    )
    saved: dict | None = Field(
        default=None,
        description="Outcome of the guarded save_estimate (sandboxed mode only).",
    )
