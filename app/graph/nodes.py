"""The graph nodes — pure ``state -> partial update`` async functions.

Each node reuses existing building blocks instead of re-implementing them:

* ``extract_requirements`` / ``classify_components`` / ``generate_estimate`` go
  through ``LLMWrapper.complete_structured`` (Instructor + LiteLLM), behind a
  per-provider circuit breaker.
* ``search_component`` (parallel fan-out branch, one per component) and
  ``search_budgets`` (sequential variant) reuse the real retrieval via
  ``app.rag.agent_retrieval.make_retrieval_backend`` (``historical_task`` chunks).
* ``validate_and_consolidate`` applies deterministic guardrails modelled on
  ``agent_tools.validate_estimate``, converted from hours to engineer-days.
* ``human_review`` is the optional HITL gate (``interrupt()``) for ``needs_review``.
* ``*_fallback`` are the nodes' ``error_handler``s, run once retries are exhausted.

Every node body runs inside ``logfire.span("node: <name>")`` so a run produces one
span per node; the spans are cheap no-ops when Logfire is not configured.

Nodes self-wire ``get_llm_wrapper`` through a local import; tests monkeypatch
``app.dependencies.get_llm_wrapper`` and this module's ``make_retrieval_backend``
to run the graph network-free.
"""

from __future__ import annotations

import asyncio
import secrets
from statistics import median

import logfire
import structlog
from langgraph.errors import NodeError
from langgraph.types import interrupt

from app.config import get_settings
from app.graph.resilience import is_transient, llm_breaker, retrieval_breaker
from app.graph.schemas import (
    ComponentClassification,
    ConsolidatedEstimate,
    RequirementsExtraction,
)
from app.graph.state import BudgetMatch, Component, EstimationState
from app.rag.agent_retrieval import make_retrieval_backend
from app.services.llm_errors import classify_llm_error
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


async def _complete(*, model: str, **kwargs):
    """One structured LLM call off the event loop, behind the provider's circuit breaker."""
    from app.dependencies import get_llm_wrapper

    return await asyncio.to_thread(
        llm_breaker(model).call_sync,
        get_llm_wrapper().complete_structured,
        model_override=model,
        **kwargs,
    )


def _reason(error: BaseException) -> str:
    """Short, safe cause label: the LLM failure code, or the exception type if unknown."""
    code = classify_llm_error(error).code
    return type(error).__name__ if code == "unexpected_error" else code


def _degraded_note(node: str, model: str, error: BaseException) -> str:
    return f"{node} degraded to fallback model {model} after {_reason(error)}."


async def _extract(state: EstimationState, model: str) -> dict:
    # An unpredictable per-run tag cannot be closed early by the transcript.
    tag = secrets.token_hex(8)
    result, _meta = await _complete(
        model=model,
        system_prompt=f"{_EXTRACT_SYSTEM_PROMPT}\n\n{untrusted_data_instructions(tag)}",
        user_message=frame_untrusted_input(state["transcript"], tag),
        response_model=RequirementsExtraction,
    )
    requirements = [r.strip() for r in result.requirements if r.strip()]
    log.info("graph_node_extract_requirements", requirements=len(requirements))
    return {"requirements": requirements}


async def extract_requirements(state: EstimationState) -> dict:
    """Transcript → a flat list of requirements (structured LLM call)."""
    with logfire.span("node: extract_requirements"):
        return await _extract(state, get_settings().GRAPH_EXTRACTION_MODEL)


async def extract_requirements_fallback(
    state: EstimationState, error: NodeError
) -> dict:
    """Error handler: retries exhausted / circuit open → same call on ``FALLBACK_MODEL``."""
    settings = get_settings()
    if settings.FALLBACK_MODEL == settings.GRAPH_EXTRACTION_MODEL:
        raise error.error
    with logfire.span("node: extract_requirements (fallback)"):
        update = await _extract(state, settings.FALLBACK_MODEL)
    return {
        **update,
        "errors": [_degraded_note("extract_requirements", settings.FALLBACK_MODEL, error.error)],
    }


async def _classify(state: EstimationState, model: str) -> dict:
    requirements = state.get("requirements") or []
    user_message = "Requirements:\n" + "\n".join(f"- {r}" for r in requirements)
    result, _meta = await _complete(
        model=model,
        system_prompt=_CLASSIFY_SYSTEM_PROMPT,
        user_message=user_message,
        response_model=ComponentClassification,
    )
    components: list[Component] = [
        {"name": c.name.strip(), "category": c.category.strip()}
        for c in result.components
        if c.name.strip()
    ]
    log.info("graph_node_classify_components", components=len(components))
    return {"components": components}


async def classify_components(state: EstimationState) -> dict:
    """Requirements → components with a category (structured LLM call)."""
    with logfire.span("node: classify_components"):
        return await _classify(state, get_settings().GRAPH_EXTRACTION_MODEL)


async def classify_components_fallback(
    state: EstimationState, error: NodeError
) -> dict:
    """Error handler: retries exhausted / circuit open → same call on ``FALLBACK_MODEL``."""
    settings = get_settings()
    if settings.FALLBACK_MODEL == settings.GRAPH_EXTRACTION_MODEL:
        raise error.error
    with logfire.span("node: classify_components (fallback)"):
        update = await _classify(state, settings.FALLBACK_MODEL)
    return {
        **update,
        "errors": [_degraded_note("classify_components", settings.FALLBACK_MODEL, error.error)],
    }


def _matches_for(component_name: str, items: list[dict]) -> list[BudgetMatch]:
    matches: list[BudgetMatch] = []
    for item in items:
        hours = item.get("estimated_hours")
        if hours is None:
            continue
        matches.append(
            {
                "component": component_name,
                "reference_budget_id": item.get("budget_id"),
                "amount": float(hours),
                "distance": float(item.get("distance", 0.0)),
            }
        )
    return matches


def _search_failure(component_name: str, error: BaseException) -> str:
    log.warning(
        "graph_node_search_budgets_error",
        component=component_name,
        error=str(error)[:200],
    )
    return f"search_budgets failed for {component_name!r}: {error}"


def _search_backend():
    settings = get_settings()
    return make_retrieval_backend(
        top_k=settings.AGENT_SEARCH_TOP_K,
        distance_threshold=settings.AGENT_SEARCH_DISTANCE_THRESHOLD,
    )


async def search_budgets(state: EstimationState) -> dict:
    """Sequential variant: retrieve each component's references one after another.

    Kept behind ``GRAPH_SEARCH_PARALLEL=false`` as the A/B baseline and rollback of
    the parallel ``search_component`` fan-out. A per-component failure is soft: it
    is appended to ``errors`` and the loop continues with the next component.
    """
    with logfire.span("node: search_budgets"):
        backend = _search_backend()
        breaker = retrieval_breaker()
        components = state.get("components") or []
        matches: list[BudgetMatch] = []
        errors: list[str] = []
        for component in components:
            query = f"{component['name']} ({component['category']})"
            try:
                items = await breaker.call_async(backend, query, None)
            except Exception as exc:  # noqa: BLE001 — soft-fail one component.
                errors.append(_search_failure(component["name"], exc))
                continue
            matches.extend(_matches_for(component["name"], items))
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


async def search_component(state: dict) -> dict:
    """Fan-out BRANCH: retrieve the references of ONE component.

    ``state`` is the ``Send`` argument ``{"component": {...}}``, not the whole graph
    state. Transient failures propagate so the node's ``RetryPolicy`` retries just
    this component; any other failure (and an open circuit) is a soft failure
    appended to ``errors``. Exhausted retries land in ``search_component_fallback``.
    """
    component: Component = state["component"]
    with logfire.span("node: search_component", component=component["name"]):
        query = f"{component['name']} ({component['category']})"
        try:
            items = await retrieval_breaker().call_async(_search_backend(), query, None)
        except Exception as exc:  # noqa: BLE001
            if is_transient(exc):
                raise
            return {"errors": [_search_failure(component["name"], exc)]}
        matches = _matches_for(component["name"], items)
        log.info(
            "graph_node_search_component",
            component=component["name"],
            matches=len(matches),
        )
        return {"budget_matches": matches}


async def search_component_fallback(state: dict, error: NodeError) -> dict:
    """Error handler: retries/timeout exhausted → soft-fail just this component."""
    return {"errors": [_search_failure(state["component"]["name"], error.error)]}


def _norm(name: str) -> str:
    """Normalise a component name: the LLM may echo a ``[category]`` suffix or re-case it."""
    return name.split("[", 1)[0].strip().lower()


def _references_for(component: str, matches: list[BudgetMatch]) -> list[float]:
    """The historical reference hours retrieved for one component."""
    target = _norm(component)
    return [m["amount"] for m in matches if _norm(m["component"]) == target]


async def _generate(state: EstimationState, model: str) -> dict:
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

    result, _meta = await _complete(
        model=model,
        system_prompt=_GENERATE_SYSTEM_PROMPT,
        user_message=user_message,
        response_model=ConsolidatedEstimate,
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


async def generate_estimate(state: EstimationState) -> dict:
    """Consolidate components + their budget matches into a structured estimate."""
    with logfire.span("node: generate_estimate"):
        return await _generate(state, get_settings().GRAPH_GENERATION_MODEL)


DETERMINISTIC_FALLBACK = "deterministic"


def _deterministic_estimate(state: EstimationState) -> dict:
    """LLM-free estimate: per component, the rounded median of its references in days.

    The same method the consolidation prompt asks the model to follow, so it is a
    reasonable (if unrefined) stand-in. Flagged ``fallback`` so validation forces
    human review.
    """
    matches = state.get("budget_matches") or []
    components: list[dict] = []
    for component in state.get("components") or []:
        refs = _references_for(component["name"], matches)
        if refs:
            days = max(1, round(median(refs) / HOURS_PER_DAY))
            rationale = f"Median of {len(refs)} historical reference(s) ÷ {HOURS_PER_DAY:.0f}h/day."
        else:
            days = None
            rationale = "No historical references; left unbudgeted."
        components.append(
            {"name": component["name"], "engineer_days": days, "rationale": rationale}
        )
    total = sum(c["engineer_days"] or 0 for c in components)
    return {
        "components": components,
        "total_engineer_days": total,
        "confidence": "low",
        "reasoning": "Deterministic fallback: the LLM was unavailable.",
        "fallback": DETERMINISTIC_FALLBACK,
    }


async def generate_estimate_fallback(state: EstimationState, error: NodeError) -> dict:
    """Error handler: ``FALLBACK_MODEL`` first, then the deterministic estimate."""
    settings = get_settings()
    reason = _reason(error.error)
    if settings.FALLBACK_MODEL != settings.GRAPH_GENERATION_MODEL:
        try:
            with logfire.span("node: generate_estimate (fallback)"):
                update = await _generate(state, settings.FALLBACK_MODEL)
            return {
                **update,
                "errors": [_degraded_note("generate_estimate", settings.FALLBACK_MODEL, error.error)],
            }
        except Exception as exc:  # noqa: BLE001 — last resort below.
            log.warning(
                "graph_generate_fallback_model_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:200],
            )
    log.warning("graph_generate_deterministic_fallback", reason=reason)
    return {
        "estimate": _deterministic_estimate(state),
        "errors": [f"generate_estimate degraded to the deterministic fallback after {reason}."],
    }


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
        estimate = state.get("estimate") or {}
        issues = _validate(estimate, state.get("budget_matches") or [])
        if estimate.get("fallback") == DETERMINISTIC_FALLBACK:
            issues.append(
                "Estimate comes from the deterministic fallback (LLM unavailable); "
                "human review required."
            )
        status = "validated" if not issues else "needs_review"
        log.info("graph_node_validate", status=status, issues=len(issues))
        update: dict = {"status": status}
        if issues:
            update["errors"] = issues
        return update


async def human_review(state: EstimationState) -> dict:
    """HUMAN GATE (HITL) — a ``needs_review`` run pauses here via ``interrupt()``.

    Resume decision shape (``Command(resume=...)``)::

        {"validated": bool, "estimate_overrides": {...}, "comment": str | None}

    ``estimate_overrides`` is shallow-merged over the estimate; when it carries
    ``components`` without a ``total_engineer_days`` the total is re-derived as the
    sum of the components. The human decision is authoritative for ``status``; the
    guardrails are re-run on the edited estimate and the issues still open are kept in
    ``review_decision`` for audit.

    ``interrupt()`` comes FIRST: on resume LangGraph re-executes the whole node, so a
    write before it (above all to the ``errors`` reducer) would be applied twice.
    """
    decision = interrupt(
        {
            "gate": "validation_review",
            "estimation_id": state.get("estimation_id"),
            "estimate": state.get("estimate"),
            "issues": state.get("errors") or [],
            "budget_matches": state.get("budget_matches") or [],
        }
    )
    with logfire.span("node: human_review"):
        decision = decision or {}
        overrides = decision.get("estimate_overrides") or {}
        estimate = {**(state.get("estimate") or {}), **overrides}
        if "components" in overrides and "total_engineer_days" not in overrides:
            estimate["total_engineer_days"] = sum(
                c.get("engineer_days") or 0 for c in estimate["components"]
            )
        remaining = _validate(estimate, state.get("budget_matches") or [])
        validated = bool(decision.get("validated"))
        log.info(
            "graph_node_human_review_resumed",
            validated=validated,
            overrides=len(overrides),
            remaining_issues=len(remaining),
        )
        return {
            "estimate": estimate,
            "status": "validated" if validated else "needs_review",
            "review_decision": {**decision, "remaining_issues": remaining},
        }
