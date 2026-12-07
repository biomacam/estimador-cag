"""Structured model output used by the supervisor router."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

NextAgent = Literal[
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "finish",
]


class SupervisorDecision(BaseModel):
    """The one specialist the router wants to run next."""

    next_agent: NextAgent
    reason: str = Field(min_length=1, max_length=500)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
