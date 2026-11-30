"""Public contract for ``POST /v1/estimate/graph``.

Transcript in, structured estimate + ``status`` out — the LangGraph machinery
underneath is invisible to callers. Separate from the node-internal LLM models in
``app/graph/schemas.py``.
"""

from __future__ import annotations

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


class GraphEstimateResponse(BaseModel):
    """The graph's terminal state, surfaced as the endpoint response.

    ``estimate`` (a ``ConsolidatedEstimate`` dump) and ``status`` are what callers
    act on; the remaining fields expose the intermediate artifacts for debugging.
    """

    estimation_id: str
    status: str = Field(description='"validated" or "needs_review".')
    estimate: dict | None = None
    requirements: list[str] = Field(default_factory=list)
    components: list[Component] = Field(default_factory=list)
    budget_matches: list[BudgetMatch] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
