"""The five graph nodes — pure ``state -> partial update`` async functions.

Each node reuses existing building blocks instead of re-implementing them:

* ``extract_requirements`` / ``classify_components`` / ``generate_estimate`` go
  through ``LLMWrapper.complete_structured`` (Instructor + LiteLLM).
* ``search_budgets`` reuses the real retrieval via
  ``app.rag.agent_retrieval.make_retrieval_backend`` (``historical_task`` chunks).
* ``validate_and_consolidate`` applies deterministic guardrails modelled on
  ``agent_tools.validate_estimate``, converted from hours to engineer-days.

Every node body runs inside ``logfire.span("node: <name>")`` so a run produces one
span per node; the spans are cheap no-ops when Logfire is not configured.

Nodes self-wire ``get_llm_wrapper`` through a local import; tests monkeypatch
``app.dependencies.get_llm_wrapper`` and this module's ``make_retrieval_backend``
to run the graph network-free.
"""

from __future__ import annotations

import asyncio
import secrets

import logfire
import structlog

from app.config import get_settings
from app.graph.schemas import (
    ComponentClassification,
    ConsolidatedEstimate,
    RequirementsExtraction,
)
from app.graph.state import BudgetMatch, Component, EstimationState
from app.rag.agent_retrieval import make_retrieval_backend
from app.services.security import frame_untrusted_input, untrusted_data_instructions

log = structlog.get_logger()

# References are historical engineer-HOURS; the estimate is in engineer-DAYS.
HOURS_PER_DAY = 8.0

_EXTRACT_SYSTEM_PROMPT = (
    "You are a software-delivery analyst. Read a raw, messy client meeting "
    "transcript and extract a flat list of the concrete requirements the client "
    "wants built. One atomic requirement per item, concise technical English, "
    "regardless of the transcript language. Ignore small talk, anecdotes and "
    "digressions. Never invent requirements the transcript gives no evidence for."
)

_CLASSIFY_SYSTEM_PROMPT = (
    "You are a solution architect. Group a list of project requirements into the "
    "distinct functional COMPONENTS needed to deliver them. Each component has a "
    "short name and a coarse category (e.g. backend, integration, mobile, "
    "analytics, frontend, infrastructure). Merge requirements that belong to the "
    "same component; keep genuinely unrelated pieces separate."
)

_GENERATE_SYSTEM_PROMPT = (
    "You are a senior estimator. Consolidate a set of components and the historical "
    "reference budgets retrieved for each (recorded in engineer-HOURS) into a single "
    "structured estimate expressed in engineer-DAYS.\n"
    "Method for each component:\n"
    "1. Convert every reference from hours to engineer-days by DIVIDING by 8 "
    "(8 working hours per day).\n"
    "2. Put the ROUNDED MEDIAN of those per-reference day values in the component's "
    "`engineer_days` field as an integer — the field itself, not just the rationale. "
    "That keeps it anchored in the historical range, not a figure you invent.\n"
    "3. If a component has NO references, set its `engineer_days` to null and say so "
    "in its rationale.\n"
    "Finally, set total_engineer_days to the exact SUM of the grounded components' "
    "engineer_days (treat null as 0 in the sum)."
)


def _is_reasoning_model(model: str) -> bool:
    return model.lower().startswith("gpt-5")


def _reasoning_effort_for(model: str) -> str | None:
    """Reasoning models (gpt-5 family) accept an effort; others must not get one."""
    return "low" if _is_reasoning_model(model) else None


def _max_tokens_for(model: str) -> int:
    """Reasoning models need ``GENERATION_MAX_TOKENS`` (hidden reasoning counts);
    plain chat models would reject that value, so they keep the wrapper default."""
    return get_settings().GENERATION_MAX_TOKENS if _is_reasoning_model(model) else 4000


async def extract_requirements(state: EstimationState) -> dict:
    """Transcript → a flat list of requirements (structured LLM call)."""
    with logfire.span("node: extract_requirements"):
        from app.dependencies import get_llm_wrapper

        # An unpredictable per-run tag cannot be closed early by the transcript.
        tag = secrets.token_hex(8)
        result, _meta = await asyncio.to_thread(
            get_llm_wrapper().complete_structured,
            system_prompt=f"{_EXTRACT_SYSTEM_PROMPT}\n\n{untrusted_data_instructions(tag)}",
            user_message=frame_untrusted_input(state["transcript"], tag),
            response_model=RequirementsExtraction,
            model_override=get_settings().GRAPH_EXTRACTION_MODEL,
        )
        requirements = [r.strip() for r in result.requirements if r.strip()]
        log.info("graph_node_extract_requirements", requirements=len(requirements))
        return {"requirements": requirements}


async def classify_components(state: EstimationState) -> dict:
    """Requirements → components with a category (structured LLM call)."""
    with logfire.span("node: classify_components"):
        from app.dependencies import get_llm_wrapper

        requirements = state.get("requirements") or []
        user_message = "Requirements:\n" + "\n".join(f"- {r}" for r in requirements)
        result, _meta = await asyncio.to_thread(
            get_llm_wrapper().complete_structured,
            system_prompt=_CLASSIFY_SYSTEM_PROMPT,
            user_message=user_message,
            response_model=ComponentClassification,
            model_override=get_settings().GRAPH_EXTRACTION_MODEL,
        )
        components: list[Component] = [
            {"name": c.name.strip(), "category": c.category.strip()}
            for c in result.components
            if c.name.strip()
        ]
        log.info("graph_node_classify_components", components=len(components))
        return {"components": components}


async def search_budgets(state: EstimationState) -> dict:
    """For each component, retrieve historical references (sequentially).

    Returns only the NEW matches; the ``operator.add`` reducer appends them to the
    accumulator. A per-component retrieval failure is soft: it is appended to
    ``errors`` and the loop continues with the next component.
    """
    with logfire.span("node: search_budgets"):
        settings = get_settings()
        backend = make_retrieval_backend(
            top_k=settings.AGENT_SEARCH_TOP_K,
            distance_threshold=settings.AGENT_SEARCH_DISTANCE_THRESHOLD,
        )
        components = state.get("components") or []
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        for component in components:
            query = f"{component['name']} ({component['category']})"
            try:
                items = await backend(query, None)
            except Exception as exc:  # noqa: BLE001 — soft-fail one component.
                log.warning(
                    "graph_node_search_budgets_error",
                    component=component["name"],
                    error=str(exc)[:200],
                )
                errors.append(f"search_budgets failed for {component['name']!r}: {exc}")
                continue
            for item in items:
                hours = item.get("estimated_hours")
                if hours is None:
                    continue
                matches.append(
                    {
                        "component": component["name"],
                        "reference_budget_id": item.get("budget_id"),
                        "amount": float(hours),
                        "distance": float(item.get("distance", 0.0)),
                    }
                )
        log.info(
            "graph_node_search_budgets",
            components=len(components),
            matches=len(matches),
            errors=len(errors),
        )
        update: dict = {"budget_matches": matches}
        if errors:
            update["errors"] = errors
        return update


def _norm(name: str) -> str:
    """Normalise a component name: the LLM may echo a ``[category]`` suffix or re-case it."""
    return name.split("[", 1)[0].strip().lower()


def _references_for(component: str, matches: list[BudgetMatch]) -> list[float]:
    """The historical reference hours retrieved for one component."""
    target = _norm(component)
    return [m["amount"] for m in matches if _norm(m["component"]) == target]


async def generate_estimate(state: EstimationState) -> dict:
    """Consolidate components + their budget matches into a structured estimate."""
    with logfire.span("node: generate_estimate"):
        from app.dependencies import get_llm_wrapper

        components = state.get("components") or []
        matches = state.get("budget_matches") or []
        lines: list[str] = []
        for component in components:
            refs = _references_for(component["name"], matches)
            ref_text = ", ".join(f"{h:.0f}h" for h in refs) if refs else "no references"
            lines.append(
                f"- {component['name']} [{component['category']}]: references = {ref_text}"
            )
        user_message = (
            "Components and their historical reference budgets:\n" + "\n".join(lines)
        )

        model = get_settings().GRAPH_GENERATION_MODEL
        result, _meta = await asyncio.to_thread(
            get_llm_wrapper().complete_structured,
            system_prompt=_GENERATE_SYSTEM_PROMPT,
            user_message=user_message,
            response_model=ConsolidatedEstimate,
            model_override=model,
            max_tokens=_max_tokens_for(model),
            reasoning_effort=_reasoning_effort_for(model),
        )
        log.info(
            "graph_node_generate_estimate",
            components=len(result.components),
            total_engineer_days=result.total_engineer_days,
            confidence=result.confidence,
        )
        return {"estimate": result.model_dump()}


def _validate(estimate: dict, matches: list[BudgetMatch]) -> list[str]:
    """Deterministic guardrails; returns the issues found (empty == clean).

    Each component's engineer-days must lie within [0.5×min, 2×max] of its
    references converted to days, and the total must be present, positive and
    equal to the sum of the components.
    """
    issues: list[str] = []
    component_sum = 0.0
    for component in estimate.get("components") or []:
        name = component.get("name", "?")
        days = component.get("engineer_days")
        refs_hours = _references_for(name, matches)
        if days is not None:
            component_sum += days
        if not refs_hours:
            issues.append(f"{name!r} has no historical reference (unbudgeted).")
            continue
        if days is None:
            continue
        refs_days = [h / HOURS_PER_DAY for h in refs_hours]
        low = min(refs_days) * 0.5
        high = max(refs_days) * 2.0
        if not (low <= days <= high):
            issues.append(
                f"{name!r} estimate {days}d is outside the plausible range "
                f"[{round(low, 1)}, {round(high, 1)}]d implied by its references."
            )

    total = estimate.get("total_engineer_days")
    if total is None:
        issues.append("Total engineer-days is missing.")
    else:
        if total <= 0:
            issues.append("Total engineer-days is non-positive.")
        if abs(component_sum - total) > 0.5:
            issues.append(
                f"Total {total}d does not match the sum of components "
                f"({round(component_sum, 1)}d)."
            )
    return issues


async def validate_and_consolidate(state: EstimationState) -> dict:
    """Run the guardrails and set ``status`` (``validated`` | ``needs_review``).

    Every issue is appended to the ``errors`` accumulator for the caller.
    """
    with logfire.span("node: validate_and_consolidate"):
        issues = _validate(
            state.get("estimate") or {}, state.get("budget_matches") or []
        )
        status = "validated" if not issues else "needs_review"
        log.info("graph_node_validate", status=status, issues=len(issues))
        update: dict = {"status": status}
        if issues:
            update["errors"] = issues
        return update
