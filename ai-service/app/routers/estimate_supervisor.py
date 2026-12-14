"""Start, resume and inspect the hand-built supervisor estimation graph."""

from __future__ import annotations

from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request
from langgraph.types import Command

from app.graph.resilience import is_transient
from app.graph.supervisor.build import supervisor_run_config
from app.graph.supervisor.state import privilege_violations
from app.rag.observability import get_request_id, log_stage
from app.rag.rate_limiting import limiter
from app.rag.security import require_estimate_key
from app.schemas.supervisor_estimation import (
    SupervisorEstimateRequest,
    SupervisorEstimateResponse,
    SupervisorResumeRequest,
)
from app.services.circuit_breaker import CircuitOpenError

log = structlog.get_logger()
router = APIRouter(prefix="/v1/estimate", tags=["estimate-supervisor"])
_RETRY_AFTER_SECONDS = 30


def _require_graph(request: Request, request_id: str):
    graph = getattr(request.app.state, "supervisor_graph", None)
    if graph is None:
        log.error("supervisor_graph_unavailable", request_id=request_id)
        raise HTTPException(
            status_code=503, detail="Supervisor graph is not available."
        )
    return graph


def _failure(exc: Exception, request_id: str, event: str) -> HTTPException:
    log.error(
        event,
        request_id=request_id,
        error_type=type(exc).__name__,
        error=str(exc)[:300],
    )
    if isinstance(exc, CircuitOpenError) or is_transient(exc):
        return HTTPException(
            status_code=503,
            detail="A dependency is temporarily unavailable; retry shortly.",
            headers={"Retry-After": str(_RETRY_AFTER_SECONDS)},
        )
    return HTTPException(status_code=502, detail="Failed to run the supervisor.")


def _response(estimation_id: str, values: dict, interrupts=(), *, paused=False):
    pending_review = None
    if interrupts:
        payload = interrupts[0].value or {}
        pending_review = {
            "gate": payload.get("gate", "low_confidence_review"),
            "estimation_id": estimation_id,
            "reasons": payload.get("reasons") or [],
            "confidence": payload.get("confidence"),
            "threshold": payload.get("threshold"),
            "estimate": payload.get("estimate"),
            "validation": payload.get("validation"),
        }
    return SupervisorEstimateResponse(
        estimation_id=estimation_id,
        state="paused" if paused or pending_review else "completed",
        status=(
            "awaiting_human_review"
            if pending_review
            else (values.get("status") or "needs_review")
        ),
        pending_review=pending_review,
        estimate=values.get("estimate"),
        confidence=values.get("confidence"),
        requirements=values.get("requirements") or [],
        components=values.get("components") or [],
        budget_matches=values.get("budget_matches") or [],
        validation=values.get("validation"),
        human_decision=values.get("human_decision"),
        errors=values.get("errors") or [],
        routing_history=values.get("routing_history") or [],
        agent_contributions=values.get("agent_contributions") or [],
        privilege_violations=privilege_violations(values),
        proposals=values.get("proposals") or [],
        divergence=values.get("divergence"),
        synthesis=values.get("synthesis"),
        saved=values.get("saved"),
    )


@router.post(
    "/supervisor",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("10/minute")
async def estimate_supervisor(
    request: Request, payload: SupervisorEstimateRequest
) -> SupervisorEstimateResponse:
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)
    estimation_id = payload.estimation_id or str(uuid4())
    try:
        with log_stage("supervisor_estimate", request_id, estimation_id=estimation_id):
            result = await graph.ainvoke(
                {"transcript": payload.transcript, "estimation_id": estimation_id},
                supervisor_run_config(estimation_id),
            )
    except Exception as exc:
        raise _failure(exc, request_id, "supervisor_estimate_failed") from exc
    return _response(estimation_id, result, result.get("__interrupt__"))


@router.post(
    "/supervisor/{estimation_id}/resume",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("10/minute")
async def resume_supervisor(
    request: Request, estimation_id: str, payload: SupervisorResumeRequest
) -> SupervisorEstimateResponse:
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)
    config = supervisor_run_config(estimation_id)
    try:
        snapshot = await graph.aget_state(config)
        if not snapshot.next:
            raise HTTPException(
                status_code=409,
                detail="No pending human gate for this estimation_id "
                "(already completed or unknown).",
            )
        with log_stage(
            "supervisor_estimate_resume", request_id, estimation_id=estimation_id
        ):
            result = await graph.ainvoke(
                Command(resume=payload.model_dump(exclude_none=True)), config
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise _failure(exc, request_id, "supervisor_estimate_resume_failed") from exc
    return _response(estimation_id, result, result.get("__interrupt__"))


@router.get(
    "/supervisor/{estimation_id}/state",
    response_model=SupervisorEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("60/minute")
async def supervisor_state(
    request: Request, estimation_id: str
) -> SupervisorEstimateResponse:
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)
    try:
        snapshot = await graph.aget_state(supervisor_run_config(estimation_id))
    except Exception as exc:
        raise _failure(exc, request_id, "supervisor_state_failed") from exc
    if not snapshot.created_at and not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    return _response(
        estimation_id,
        snapshot.values or {},
        getattr(snapshot, "interrupts", None),
        paused=bool(snapshot.next),
    )
