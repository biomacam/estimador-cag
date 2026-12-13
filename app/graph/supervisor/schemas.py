"""Structured model output used by the supervisor router."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.graph.schemas import Confidence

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


Stance = Literal["conservative", "aggressive"]


class EstimateProposal(BaseModel):
    """One competing estimate produced independently from a single stance."""

    stance: Stance = Field(description="Which estimator produced this proposal.")
    total_engineer_days: int = Field(
        ge=0, description="This stance's headline effort in engineer-days."
    )
    assumptions: list[str] = Field(
        default_factory=list,
        description="The load-bearing assumptions this number rests on.",
    )
    risks: list[str] = Field(
        default_factory=list,
        description="What could make the real effort diverge from this number.",
    )
    reasoning: str = Field(description="One paragraph: how the number was reached.")


class SynthesizedEstimate(BaseModel):
    """The synthesizer's output: a range that keeps the disagreement, never an average."""

    low: int = Field(ge=0, description="Lower bound of the range (engineer-days).")
    high: int = Field(ge=0, description="Upper bound of the range (engineer-days).")
    driving_assumptions: list[str] = Field(
        default_factory=list,
        description="The assumptions that most move the number between low and high.",
    )
    open_questions: list[str] = Field(
        default_factory=list,
        description="Questions whose answers would narrow the range.",
    )
    confidence: Confidence = Field(
        default="medium", description="Confidence in the range as a whole."
    )
    reasoning: str = Field(
        description="Short prose on how the bracket was set — explicitly NOT an average."
    )
