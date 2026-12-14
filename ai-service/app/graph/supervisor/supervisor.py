"""Hand-built state router: the model chooses a worker; code enforces the route."""

from __future__ import annotations

import asyncio

import logfire
import structlog
from langgraph.types import Command

from app.config import get_settings
from app.graph.supervisor.schemas import SupervisorDecision
from app.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

_ORDER = (
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
)

_SYSTEM_PROMPT = """\
You route a software-estimation graph. Do not estimate or call tools yourself.
Read the current state summary and choose the one specialist that should run next.
Choose only an agent whose prerequisites are ready and that has not already run.
Choose "finish" only after coherence_validator has run. Give a concise reason.
"""


def _already_dispatched(agent: str, state: SupervisorState) -> bool:
    return any(
        record.get("next_agent") == agent
        for record in state.get("routing_history") or []
    )


def _inputs_ready(agent: str, state: SupervisorState) -> bool:
    if agent == "requirements_extractor":
        return bool(state.get("transcript"))
    if agent == "budget_searcher":
        return _already_dispatched("requirements_extractor", state)
    if agent == "estimate_generator":
        return _already_dispatched("budget_searcher", state)
    if agent == "coherence_validator":
        return state.get("estimate") is not None
    return False


def _is_legal(target: str, state: SupervisorState) -> bool:
    if target == "finish":
        return _already_dispatched("coherence_validator", state)
    if target not in _ORDER:
        return False
    return _inputs_ready(target, state) and not _already_dispatched(target, state)


def _fallback_next(state: SupervisorState) -> str:
    for agent in _ORDER:
        if _is_legal(agent, state):
            return agent
    return "finish"


def _state_summary(state: SupervisorState) -> str:
    components = state.get("components") or []
    matches = state.get("budget_matches") or []
    history = state.get("routing_history") or []
    return "\n".join(
        (
            "Current estimation state:",
            f"- transcript characters: {len(state.get('transcript') or '')}",
            f"- requirements: {len(state.get('requirements') or [])}",
            f"- components: {len(components)}",
            f"- budget references: {len(matches)}",
            f"- estimate: {'present' if state.get('estimate') is not None else 'absent'}",
            f"- validation: {state.get('status') or 'not run'}",
            "- dispatched agents: "
            + (", ".join(r["next_agent"] for r in history) or "none"),
        )
    )


async def supervisor(state: SupervisorState) -> Command:
    """Choose and dispatch the next worker, recording the decision in graph state."""
    settings = get_settings()
    step = int(state.get("supervisor_steps") or 0)
    decision_confidence = None

    if step >= settings.SUPERVISOR_MAX_STEPS:
        target = "finish"
        reason = f"step limit ({settings.SUPERVISOR_MAX_STEPS}) reached"
        source = "limit"
        update_errors = [f"Supervisor step limit reached at step {step}."]
    else:
        update_errors = []
        with logfire.span("supervisor: route"):
            try:
                from app.dependencies import get_llm_wrapper

                decision, _meta = await asyncio.to_thread(
                    get_llm_wrapper().complete_structured,
                    system_prompt=_SYSTEM_PROMPT,
                    user_message=_state_summary(state),
                    response_model=SupervisorDecision,
                    model_override=settings.SUPERVISOR_ROUTER_MODEL,
                )
                target = decision.next_agent
                reason = decision.reason
                decision_confidence = decision.confidence
                source = "llm"
            except Exception as exc:  # noqa: BLE001 — routing has a deterministic fallback.
                target = _fallback_next(state)
                reason = f"router unavailable ({type(exc).__name__}); used dependency order"
                source = "fallback"
                log.error(
                    "supervisor_route_failed",
                    error_type=type(exc).__name__,
                    error=str(exc)[:200],
                    step=step,
                )

        if not _is_legal(target, state):
            proposed = target
            target = _fallback_next(state)
            reason = f"illegal route {proposed!r}; selected {target!r} by dependency order"
            source = "fallback"
            log.warning(
                "supervisor_route_overridden",
                step=step,
                proposed=proposed,
                chosen=target,
            )

    if target == "finish":
        goto = "human_review_gate"
    else:
        goto = target

    log.info(
        "supervisor_route",
        step=step,
        next_agent=target,
        goto=goto,
        source=source,
        reason=reason[:200],
    )
    update: dict = {
        "next_agent": target,
        "route_reason": reason,
        "supervisor_steps": step + 1,
        "routing_history": [
            {
                "step": step,
                "next_agent": target,
                "reason": reason,
                "source": source,
                "decision_confidence": decision_confidence,
            }
        ],
    }
    if update_errors:
        update["errors"] = update_errors
        update["status"] = "needs_review"
    return Command(goto=goto, update=update)
