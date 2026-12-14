"""Conductor for the two-phase agent: wires the agentic loop to the RAG pieces.

This is the one place where ``app.agentic`` (the hand-written loop) meets
``app.rag`` (retrieval, per-task consensus, citation verification):

* :func:`agent_propose_structure` — phase 1. Runs ``run_structure_agent`` and maps
  its RAG-free ``AgentStructure`` onto the RAG ``Estimate`` contract
  (``engineer_days=None`` / ``grounded=False`` — hours come later).
* :func:`agent_estimate_task_hours` — phase 2, HYBRID. Runs the deterministic
  per-task consensus first, hands ONLY the tasks it could not ground to the
  recovery loop, and merges what the agent recovers back in.

The async OpenAI client is injected by the caller (e.g.
``app.dependencies.get_async_openai_client``), never imported here.
"""

from __future__ import annotations

import structlog

from app.agentic.agent_schemas import AgentStructure, AgentTaskRef, AgentTrace
from app.agentic.two_phase_loop import (
    run_structure_agent,
    run_task_hours_recovery_agent,
)
from app.rag.agent_retrieval import make_retrieval_backend
from app.rag.prompt_builder import build_structure_user_message
from app.rag.schemas import (
    Estimate,
    EstimationQuery,
    GenerateResult,
    TaskHoursEstimate,
    TaskHoursModuleInput,
    TaskHoursResult,
    TaskItem,
    WorkModule,
)
from app.rag.task_hours import distance_weighted_consensus, estimate_all
from app.rag.validation import check_coherence, verify_citations

log = structlog.get_logger()

# A grounded task below this reliability is worth a recovery re-search: the
# deterministic pass matched *something*, but so weakly the agent may do better.
LOW_RELIABILITY = 0.35


def _structure_to_estimate(structure: AgentStructure) -> Estimate:
    """Map the agent's structure onto ``Estimate``: every task ungrounded and hourless."""
    modules = [
        WorkModule(
            name=m.name,
            description=m.description,
            tasks=[
                TaskItem(
                    name=t.name, description=t.description, grounded=False, sources=[]
                )
                for t in m.tasks
            ],
        )
        for m in structure.modules
    ]
    return Estimate(
        total_engineer_days=None,
        modules=modules,
        duration_weeks=None,
        sources=[],
        assumptions=[],
        confidence=structure.confidence if modules else "insufficient",
        reasoning=structure.reasoning,
        insufficient_context_explanation=None if modules else structure.reasoning,
    )


async def agent_propose_structure(
    query: EstimationQuery,
    *,
    client,
    model: str,
    reasoning_effort: str = "medium",
    persona: str | None = None,
) -> GenerateResult:
    """Phase 1 — the agent decides the module→task structure.

    Returns the same ``GenerateResult`` shape as the generate stage plus the
    agent's one-step trace. The citation report has every line ``insufficient``
    (no sources yet) and no dangling ids.
    """
    structure, trace = await run_structure_agent(
        build_structure_user_message(query),
        client=client,
        model=model,
        reasoning_effort=reasoning_effort,
        persona=persona,
    )
    estimate = _structure_to_estimate(structure)
    return GenerateResult(
        estimate=estimate,
        fabricated_source_ids=[],
        citation_report=verify_citations(estimate, set()),
        coherent=check_coherence(estimate),
        agent_trace=trace,
    )


def _flag_reason(est: TaskHoursEstimate) -> str | None:
    """Why (if at all) a deterministic estimate is worth handing to the agent."""
    if not est.has_match:
        return "no historical analog under the distance threshold"
    if est.hours_range is not None:
        return "historical analogs contradict (a range, not a point)"
    if est.reliability is not None and est.reliability < LOW_RELIABILITY:
        return f"low reliability ({est.reliability})"
    return None


async def agent_estimate_task_hours(
    modules: list[TaskHoursModuleInput],
    *,
    client,
    model: str,
    reasoning_effort: str = "medium",
    max_iterations: int = 10,
    top_k: int | None = None,
    distance_threshold: float | None = None,
    persona: str | None = None,
) -> TaskHoursResult:
    """Phase 2 — deterministic per-task hours, then agent recovery on the flagged ones.

    The agent is never invoked when nothing needs recovery (or there is no
    client): zero extra cost in the happy path. Only tasks the agent actually
    grounded are overwritten; the rest keep the deterministic result.
    """
    base = await estimate_all(
        modules, top_k=top_k, distance_threshold=distance_threshold
    )

    descriptions = {(m.name, t.name): t.description for m in modules for t in m.tasks}
    flagged: list[AgentTaskRef] = []
    for est in base.tasks:
        reason = _flag_reason(est)
        if reason is None:
            continue
        flagged.append(
            AgentTaskRef(
                module=est.module,
                task=est.task,
                description=descriptions.get((est.module, est.task)),
                reason=reason,
            )
        )

    if not flagged or client is None:
        return TaskHoursResult(tasks=base.tasks, agent_trace=AgentTrace())

    log.info(
        "agent_hours_recovery_flagged", flagged=len(flagged), total=len(base.tasks)
    )
    run = await run_task_hours_recovery_agent(
        flagged,
        client=client,
        model=model,
        reasoning_effort=reasoning_effort,
        max_iterations=max_iterations,
        retrieval_backend=make_retrieval_backend(top_k, distance_threshold),
        consensus_fn=distance_weighted_consensus,
        persona=persona,
    )

    recovered = {
        (d.module, d.task): d
        for d in run.derivations
        if d.has_match and d.estimated_hours is not None
    }
    merged: list[TaskHoursEstimate] = []
    for est in base.tasks:
        d = recovered.get((est.module, est.task))
        if d is None:
            merged.append(est)
            continue
        merged.append(
            est.model_copy(
                update={
                    "estimated_hours": d.estimated_hours,
                    "reliability": d.reliability,
                    "has_match": True,
                    # The agent recovered a point estimate; the stale range no longer applies.
                    "hours_range": None,
                }
            )
        )

    log.info(
        "agent_hours_recovery_merged",
        flagged=len(flagged),
        recovered=len(recovered),
        stopped_reason=run.stopped_reason,
    )
    return TaskHoursResult(tasks=merged, agent_trace=run.trace)
