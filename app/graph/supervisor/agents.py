"""Specialist nodes with per-agent tool allowlists and auditable actions."""

from __future__ import annotations

import asyncio
from time import perf_counter

import logfire
import structlog

from app.config import get_settings
from app.graph.nodes import (
    _GENERATE_SYSTEM_PROMPT,
    HOURS_PER_DAY,
    _max_tokens_for,
    _norm,
    _reasoning_effort_for,
    _references_for,
    _validate,
    classify_components,
    extract_requirements,
)
from app.graph.schemas import ConsolidatedEstimate
from app.graph.state import BudgetMatch, Component
from app.graph.supervisor.competition import COMPETITION_GRAPH, compute_divergence
from app.graph.supervisor.privilege import (
    CALCULATE_TOOL,
    guarded_dispatch,
    record_model_action,
)
from app.graph.supervisor.sandbox import (
    PERSISTENCE_AGENT,
    SAVE_ESTIMATE_TOOL,
    ActionRequest,
    execute_guarded,
)
from app.graph.supervisor.state import SupervisorState
from app.rag.agent_retrieval import make_retrieval_backend
from app.rag.task_hours import distance_weighted_consensus

log = structlog.get_logger()


def _step_of(state: SupervisorState) -> int:
    return int(state.get("supervisor_steps") or 0)


async def requirements_extractor(state: SupervisorState) -> dict:
    """Extract requirements and classify components without using business tools."""
    with logfire.span("agent: requirements_extractor"):
        settings = get_settings()
        step = _step_of(state)
        estimation_id = state.get("estimation_id")
        model = settings.GRAPH_EXTRACTION_MODEL

        started = perf_counter()
        extracted = await extract_requirements(state)
        contribution_extract = record_model_action(
            "requirements_extractor",
            "extract_requirements",
            step=step,
            estimation_id=estimation_id,
            model=model,
            summary=f"{len(extracted['requirements'])} requirements extracted",
            duration_ms=int((perf_counter() - started) * 1000),
        )

        started = perf_counter()
        classified = await classify_components({**state, **extracted})
        components: list[Component] = classified["components"]
        contribution_classify = record_model_action(
            "requirements_extractor",
            "classify_components",
            step=step,
            estimation_id=estimation_id,
            model=model,
            summary=f"{len(components)} components: "
            + ", ".join(component["name"] for component in components[:5]),
            duration_ms=int((perf_counter() - started) * 1000),
        )
        log.info(
            "supervisor_agent_requirements_extractor",
            requirements=len(extracted["requirements"]),
            components=len(components),
        )
        return {
            **extracted,
            **classified,
            "agent_contributions": [contribution_extract, contribution_classify],
        }


async def budget_searcher(state: SupervisorState) -> dict:
    """Search references once per component through the guarded search tool."""
    with logfire.span("agent: budget_searcher"):
        settings = get_settings()
        step = _step_of(state)
        estimation_id = state.get("estimation_id")
        backend = make_retrieval_backend(
            settings.AGENT_SEARCH_TOP_K, settings.AGENT_SEARCH_DISTANCE_THRESHOLD
        )
        matches: list[BudgetMatch] = []
        contributions: list[dict] = []
        errors: list[str] = []

        for component in state.get("components") or []:
            result, contribution = await guarded_dispatch(
                "budget_searcher",
                "search_budgets",
                {
                    "query": f"{component['name']} ({component['category']})",
                    "filters": {
                        "sectors": None,
                        "component_type": component["category"],
                    },
                },
                step=step,
                estimation_id=estimation_id,
                backend=backend,
            )
            contributions.append(contribution)
            if not result.get("ok", True) and result.get("error"):
                errors.append(
                    f"budget search failed for {component['name']!r}: "
                    f"{result.get('summary')}"
                )
                continue
            for item in result.get("items") or []:
                hours = item.get("estimated_hours")
                if hours is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item.get("budget_id"),
                        "amount": float(hours),
                        "distance": float(item.get("distance") or 0.0),
                    }
                )

        log.info(
            "supervisor_agent_budget_searcher",
            components=len(state.get("components") or []),
            matches=len(matches),
        )
        update: dict = {
            "budget_matches": matches,
            "agent_contributions": contributions,
        }
        if errors:
            update["errors"] = errors
        return update


def _reference_rows_for(
    component: str, matches: list[BudgetMatch]
) -> list[BudgetMatch]:
    target = _norm(component)
    return [match for match in matches if _norm(match["component"]) == target]


async def estimate_generator(state: SupervisorState) -> dict:
    """Anchor components with deterministic consensus, then consolidate with the LLM."""
    with logfire.span("agent: estimate_generator"):
        settings = get_settings()
        from app.dependencies import get_llm_wrapper

        wrapper = get_llm_wrapper()
        step = _step_of(state)
        estimation_id = state.get("estimation_id")
        components = state.get("components") or []
        matches = state.get("budget_matches") or []
        anchors: list[dict] = []
        contributions: list[dict] = []

        for component in components:
            rows = _reference_rows_for(component["name"], matches)
            if not rows:
                anchors.append({"name": component["name"], "has_match": False})
                continue
            result, contribution = await guarded_dispatch(
                "estimate_generator",
                CALCULATE_TOOL,
                {
                    "module": component["category"],
                    "task": component["name"],
                    "neighbors": [
                        {
                            "estimated_hours": int(row["amount"]),
                            "distance": float(row["distance"]),
                            "source_id": None,
                            "budget_id": row.get("reference_budget_id"),
                        }
                        for row in rows
                    ],
                },
                step=step,
                estimation_id=estimation_id,
                consensus_fn=distance_weighted_consensus,
            )
            contributions.append(contribution)
            anchors.append(
                {
                    "name": component["name"],
                    "estimated_hours": result.get("estimated_hours"),
                    "reliability": result.get("reliability"),
                    "dispersion": result.get("dispersion"),
                    "has_match": bool(result.get("has_match")),
                }
            )

        anchor_by_name = {anchor["name"]: anchor for anchor in anchors}
        lines: list[str] = []
        for component in components:
            references = _references_for(component["name"], matches)
            reference_text = (
                ", ".join(f"{hours:.0f}h" for hours in references)
                if references
                else "no references"
            )
            anchor = anchor_by_name.get(component["name"]) or {}
            if anchor.get("has_match"):
                anchor_text = (
                    f" | consensus anchor = {anchor['estimated_hours']}h "
                    f"(reliability {anchor.get('reliability')})"
                )
            else:
                anchor_text = " | no consensus anchor (no historical analog)"
            lines.append(
                f"- {component['name']} [{component['category']}]: "
                f"references = {reference_text}{anchor_text}"
            )

        model = settings.GRAPH_GENERATION_MODEL
        started = perf_counter()
        result, _meta = await asyncio.to_thread(
            wrapper.complete_structured,
            system_prompt=_GENERATE_SYSTEM_PROMPT,
            user_message="Components, their historical reference budgets and the "
            "deterministic consensus anchors:\n" + "\n".join(lines),
            response_model=ConsolidatedEstimate,
            model_override=model,
            max_tokens=_max_tokens_for(model),
            reasoning_effort=_reasoning_effort_for(model),
        )
        contributions.append(
            record_model_action(
                "estimate_generator",
                "consolidate_estimate",
                step=step,
                estimation_id=estimation_id,
                model=model,
                summary=f"total {result.total_engineer_days}d over "
                f"{len(result.components)} components "
                f"(confidence {result.confidence})",
                duration_ms=int((perf_counter() - started) * 1000),
            )
        )
        log.info(
            "supervisor_agent_estimate_generator",
            components=len(result.components),
            total_engineer_days=result.total_engineer_days,
            anchored=sum(1 for anchor in anchors if anchor.get("has_match")),
        )
        return {
            "estimate": result.model_dump(),
            "component_anchors": anchors,
            "agent_contributions": contributions,
        }


def _competition_brief(state: SupervisorState, estimate: dict, anchors: list[dict]) -> str:
    """Shared evidence both competing estimators read."""
    matches = state.get("budget_matches") or []
    anchor_by_name = {anchor["name"]: anchor for anchor in anchors}
    lines = [
        (
            "Project components, historical reference budgets (engineer-hours) and "
            "deterministic consensus anchors:"
        )
    ]
    for component in state.get("components") or []:
        references = _references_for(component["name"], matches)
        reference_text = (
            ", ".join(f"{hours:.0f}h" for hours in references)
            if references
            else "no historical references"
        )
        anchor = anchor_by_name.get(component["name"]) or {}
        anchor_text = (
            f" | anchor {anchor['estimated_hours']}h" if anchor.get("has_match") else ""
        )
        lines.append(
            f"- {component['name']} [{component['category']}]: "
            f"{reference_text}{anchor_text}"
        )
    lines.append(
        "\nGrounded consolidation total (engineer-days): "
        f"{estimate.get('total_engineer_days')}"
    )
    return "\n".join(lines)


async def competitive_estimate_generator(state: SupervisorState) -> dict:
    """The estimate step run as a conservative-vs-aggressive competition.

    Keeps the ``estimate_generator`` node name, so routing and privileges are unchanged.
    The grounded estimate is produced first (same shape for the validator); the
    competition then attaches a range and publishes the arithmetic divergence, which
    the validator folds into the confidence the human gate reads.
    """
    base = await estimate_generator(state)
    with logfire.span("agent: competitive_estimate_generator"):
        step = _step_of(state)
        estimation_id = state.get("estimation_id")
        model = get_settings().GRAPH_GENERATION_MODEL
        brief = _competition_brief(
            state, base["estimate"], base.get("component_anchors") or []
        )

        started = perf_counter()
        sub = await COMPETITION_GRAPH.ainvoke({"brief": brief})
        duration_ms = int((perf_counter() - started) * 1000)
        proposals = sub.get("proposals") or []
        divergence = sub.get("divergence") or compute_divergence(proposals)
        synthesis = sub.get("synthesis") or {}

        estimate = dict(base["estimate"])
        if synthesis:
            estimate["range"] = {
                "low": synthesis.get("low"),
                "high": synthesis.get("high"),
            }
            estimate["open_questions"] = synthesis.get("open_questions") or []

        contributions = list(base.get("agent_contributions") or [])
        for proposal in proposals:
            contributions.append(
                record_model_action(
                    "estimate_generator",
                    f"competition_{proposal.get('stance')}",
                    step=step,
                    estimation_id=estimation_id,
                    model=model,
                    summary=f"{proposal.get('stance')} total = "
                    f"{proposal.get('total_engineer_days')}d",
                )
            )
        contributions.append(
            record_model_action(
                "estimate_generator",
                "competition_synthesis",
                step=step,
                estimation_id=estimation_id,
                model=model,
                summary=f"range {synthesis.get('low')}..{synthesis.get('high')}d, "
                f"divergence {divergence.get('ratio')} ({divergence.get('level')})",
                duration_ms=duration_ms,
            )
        )
        log.info(
            "supervisor_agent_competitive_estimate_generator",
            divergence=divergence.get("ratio"),
            level=divergence.get("level"),
        )
        return {
            **base,
            "estimate": estimate,
            "proposals": proposals,
            "divergence": divergence,
            "synthesis": synthesis,
            "agent_contributions": contributions,
        }


def _apply_divergence_penalty(confidence: float, divergence: dict | None) -> float:
    """Lower confidence by ``SUPERVISOR_DIVERGENCE_PENALTY * ratio`` (ratio capped at 1).

    Without a competition there is no divergence and confidence is unchanged.
    """
    ratio = float((divergence or {}).get("ratio") or 0.0)
    if ratio <= 0.0:
        return confidence
    penalty = get_settings().SUPERVISOR_DIVERGENCE_PENALTY * min(ratio, 1.0)
    return max(0.0, min(1.0, confidence - penalty))


def _confidence_score(
    estimate: dict, issues: list[str], grounded: int, total: int
) -> float:
    base = {"low": 0.3, "medium": 0.6, "high": 0.9}.get(
        estimate.get("confidence"), 0.6
    )
    ratio = grounded / total if total else 0.0
    return max(0.0, min(1.0, base * ratio - 0.1 * len(issues)))


async def coherence_validator(state: SupervisorState) -> dict:
    """Record deterministic validation facts; the review gate owns the verdict."""
    with logfire.span("agent: coherence_validator"):
        step = _step_of(state)
        estimation_id = state.get("estimation_id")
        estimate = state.get("estimate") or {}
        matches = state.get("budget_matches") or []
        components = estimate.get("components") or []

        result, contribution = await guarded_dispatch(
            "coherence_validator",
            "validate_estimate",
            {
                "components": [
                    {
                        "name": component.get("name", "?"),
                        "estimated_hours": (
                            component.get("engineer_days") or 0
                        )
                        * HOURS_PER_DAY,
                        "reference_amounts": _references_for(
                            component.get("name", "?"), matches
                        ),
                    }
                    for component in components
                ],
                "total_hours": (
                    estimate.get("total_engineer_days") or 0
                )
                * HOURS_PER_DAY,
            },
            step=step,
            estimation_id=estimation_id,
        )

        issues = _validate(estimate, matches)
        grounded = sum(
            1
            for component in components
            if _references_for(component.get("name", "?"), matches)
        )
        total = len(components)
        confidence = _confidence_score(estimate, issues, grounded, total)
        # A wide spread between the competing estimators can trip the gate on its own.
        confidence = _apply_divergence_penalty(confidence, state.get("divergence"))
        log.info(
            "supervisor_agent_coherence_validator",
            issues=len(issues),
            confidence=round(confidence, 3),
            grounded=grounded,
            total=total,
        )
        update: dict = {
            "status": "validated" if not issues else "needs_review",
            "validation": result,
            "confidence": confidence,
            "out_of_range": any(
                "outside the plausible range" in issue for issue in issues
            ),
            "grounded_components": grounded,
            "agent_contributions": [contribution],
        }
        if issues:
            update["errors"] = issues
        return update


def requesting_persistence(validator):
    """Wrap the validator so it queues the irreversible save.

    The queued write is a gate trigger: the human pause is what authorises the save
    later executed by ``persistence_agent``. Done at build time so the flag and the
    persistence node can never be enabled independently.
    """

    async def node(state: SupervisorState) -> dict:
        return {**await validator(state), "persist_requested": True}

    return node


async def persistence_agent(state: SupervisorState) -> dict:
    """The only agent allowed to write; every attempt goes through ``execute_guarded``."""
    with logfire.span("agent: persistence_agent"):
        estimation_id = state.get("estimation_id")
        request = ActionRequest(
            agent=PERSISTENCE_AGENT,
            tool=SAVE_ESTIMATE_TOOL,
            args={
                "estimation_id": estimation_id,
                "estimate": state.get("estimate") or {},
            },
            estimation_id=estimation_id,
            step=_step_of(state),
        )
        result, contribution = await execute_guarded(request, state)
        log.info(
            "supervisor_agent_persistence", outcome=contribution.get("outcome")
        )
        return {"saved": result, "agent_contributions": [contribution]}
