"""Schemas for the hand-written agents.

Four families of models live here:

* **Tool argument models** (``SearchBudgetsArgs`` …) — every
  ``json.loads(function_call.arguments)`` is validated into one of these BEFORE the
  tool runs, so a malformed or hallucinated argument raises a
  ``pydantic.ValidationError`` the loop hands back to the model as an error string
  to self-correct from.
* **Trace models** (``AgentStep`` / ``AgentTrace``) — defined in
  ``app.schemas.agent_trace`` (shared with the RAG response models) and
  re-exported here.
* **Single-shot result models** (``AgentComponent`` / ``AgentEstimate`` /
  ``AgentRunResult``) — a deliberately LIGHT final estimate, distinct from the
  heavy RAG ``Estimate``. The terminal ``responses.parse`` call in
  ``agent_loop`` fills ``AgentEstimate``.
* **Two-phase models** — phase 1 structure (``AgentStructure``: module→task tree,
  no hours) and phase 2 hours recovery (``AgentTaskRef`` / ``AgentTaskDerivation`` /
  ``AgentTaskHoursRun``), used by ``two_phase_loop``.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from app.schemas.agent_trace import AgentStep, AgentTrace  # re-export

Confidence = Literal["low", "medium", "high"]


class SearchBudgetsFilters(BaseModel):
    """Optional structural filters for a budget search.

    Mirrors the nullable ``filters`` object in the tool schema. ``None`` on a field
    means "do not constrain on this axis".
    """

    sectors: list[str] | None = Field(
        default=None,
        description="Restrict to these client sectors (e.g. ['logistics', 'industrial']).",
    )
    component_type: str | None = Field(
        default=None,
        description="Free-text hint about the kind of component (e.g. 'mobile app').",
    )


class SearchBudgetsArgs(BaseModel):
    """Validated arguments for the ``search_budgets`` tool."""

    query: str = Field(min_length=1)
    filters: SearchBudgetsFilters | None = None


class ComponentInput(BaseModel):
    """One component the agent wants costed, with its historical references."""

    name: str = Field(min_length=1)
    reference_amounts: list[float] = Field(
        description="Historical amounts (engineer-hours) for analogous work, from search_budgets."
    )


class CalculateEstimateArgs(BaseModel):
    """Validated arguments for the ``calculate_estimate`` tool."""

    components: list[ComponentInput]


class ValidateComponentInput(BaseModel):
    """One line of the estimate to validate."""

    name: str = Field(min_length=1)
    estimated_hours: float
    reference_amounts: list[float] = Field(default_factory=list)


class ValidateEstimateArgs(BaseModel):
    """Validated arguments for the ``validate_estimate`` tool."""

    components: list[ValidateComponentInput]
    total_hours: float


class DeriveTaskHoursNeighbor(BaseModel):
    """One historical analog the agent found via ``search_budgets``.

    Copied straight from a ``search_budgets`` result item, never invented.
    ``distance`` is what makes the consensus distance-weighted, so it is required.
    """

    estimated_hours: int = Field(ge=0)
    distance: float = Field(ge=0.0)
    source_id: int | None = None
    budget_id: str | None = None


class DeriveTaskHoursArgs(BaseModel):
    """Validated arguments for the ``derive_task_hours`` tool."""

    module: str = Field(min_length=1)
    task: str = Field(min_length=1)
    neighbors: list[DeriveTaskHoursNeighbor] = Field(
        description="Historical analogs (from search_budgets) whose hours anchor this task."
    )


class AgentComponent(BaseModel):
    """One costed component in the final estimate."""

    name: str
    estimated_hours: float = Field(ge=0)
    cited_chunk_ids: list[int] = Field(
        default_factory=list,
        description="DB ids of the historical chunks that grounded this component.",
    )
    rationale: str = Field(description="Why this number, in one or two sentences.")


class AgentEstimate(BaseModel):
    """The agent's final structured estimate (light — no mandatory citations)."""

    components: list[AgentComponent]
    total_hours: float = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    confidence: Confidence


class AgentRunResult(BaseModel):
    """Everything a single agent run produces: the estimate plus its trace."""

    estimate: AgentEstimate | None = Field(
        default=None,
        description="None when the loop stopped before producing a parseable estimate.",
    )
    trace: AgentTrace
    iterations: int = Field(ge=0, description="Number of Responses API round-trips.")
    stopped_reason: Literal["completed", "max_iterations", "no_final_estimate"] = (
        "completed"
    )


# --------------------------------------------------------------------------- #
# Two-phase agent — phase 1: structure proposal (no tools, no hours)          #
# --------------------------------------------------------------------------- #
class AgentTaskNode(BaseModel):
    """One task the agent proposes inside a module (structure only, no hours)."""

    name: str = Field(min_length=1)
    description: str | None = Field(default=None, description="One-line scope of the task.")


class AgentModuleNode(BaseModel):
    """One functional module the agent proposes, decomposed into tasks."""

    name: str = Field(min_length=1)
    description: str | None = Field(default=None, description="What this module covers.")
    tasks: list[AgentTaskNode] = Field(default_factory=list)


class AgentStructure(BaseModel):
    """Phase-1 output: the module→task tree, no hours, no sources.

    Deliberately RAG-free: the conductor (``app.services.agent_estimation``) maps it
    onto the RAG ``Estimate`` with ``engineer_days=None`` / ``grounded=False`` so
    the per-task hours step derives the numbers afterwards.
    """

    modules: list[AgentModuleNode] = Field(default_factory=list)
    confidence: Confidence
    reasoning: str = Field(description="How the decomposition was reasoned.")


# --------------------------------------------------------------------------- #
# Two-phase agent — phase 2: hours recovery over the flagged tasks only       #
# --------------------------------------------------------------------------- #
class AgentTaskRef(BaseModel):
    """A task the deterministic pass could not ground, plus why it was flagged."""

    module: str
    task: str
    description: str | None = None
    reason: str = Field(description="Why the deterministic pass flagged this task.")


class AgentTaskDerivation(BaseModel):
    """Hours the recovery agent derived for one flagged task.

    ``has_match=False`` means the agent searched but still found nothing usable.
    """

    module: str
    task: str
    estimated_hours: int | None = Field(default=None, ge=0)
    reliability: float | None = Field(default=None, ge=0.0, le=1.0)
    has_match: bool = False


class AgentTaskHoursRun(BaseModel):
    """Everything the phase-2 recovery loop produced: the derivations + trace."""

    derivations: list[AgentTaskDerivation] = Field(default_factory=list)
    trace: AgentTrace
    iterations: int = Field(ge=0, description="Number of Responses API round-trips.")
    stopped_reason: Literal["completed", "max_iterations"] = "completed"


__all__ = [
    "AgentComponent",
    "AgentEstimate",
    "AgentModuleNode",
    "AgentRunResult",
    "AgentStep",
    "AgentStructure",
    "AgentTaskDerivation",
    "AgentTaskHoursRun",
    "AgentTaskNode",
    "AgentTaskRef",
    "AgentTrace",
    "CalculateEstimateArgs",
    "ComponentInput",
    "Confidence",
    "DeriveTaskHoursArgs",
    "DeriveTaskHoursNeighbor",
    "SearchBudgetsArgs",
    "SearchBudgetsFilters",
    "ValidateComponentInput",
    "ValidateEstimateArgs",
]
