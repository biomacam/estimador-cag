"""``/v1/estimate/graph`` — the estimation flow as a LangGraph run.

Drives the compiled ``StateGraph`` built at startup (``app.state.graph``) with the
request's ``estimation_id`` as the checkpointer ``thread_id``, so every run is
persisted in Postgres and resumable.

* ``POST /v1/estimate/graph`` — START. Runs to the end, or — with
  ``GRAPH_HITL_ENABLED`` and a ``needs_review`` outcome — until the human gate, in
  which case the response has ``state="paused"`` and a ``pending_gate``.
* ``POST /v1/estimate/graph/{estimation_id}/resume`` — RESUME a paused run with the
  reviewer's decision (``Command(resume=...)``). 409 when nothing is pending.
* ``GET /v1/estimate/graph/{estimation_id}/state`` — the current snapshot, so a UI
  can recover a paused run after any delay.

Thin transport, same posture as the sibling estimate routers: validation in the
request schema (422), ``ESTIMATE_API_KEY`` auth (401), rate limiting (429). Failures:
a dependency that is down / rate-limited / timing out (or an open circuit) → 503
(+ ``Retry-After``); any other graph/LLM failure → 502. When the graph could not be
built at startup (e.g. the checkpointer's Postgres was unreachable)
``app.state.graph`` is ``None`` → 503.
"""

from __future__ import annotations

from uuid import uuid4

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from app.graph.build import resume_graph, run_config, run_graph
from app.graph.resilience import is_transient
from app.rag.observability import get_request_id, log_stage
from app.rag.rate_limiting import limiter
from app.rag.security import require_estimate_key
from app.schemas.graph_estimation import (
    GraphEstimateRequest,
    GraphEstimateResponse,
    GraphResumeRequest,
    PendingGate,
)
from app.services.circuit_breaker import CircuitOpenError

log = structlog.get_logger()

router = APIRouter(prefix="/v1/estimate", tags=["estimate-graph"])

_RETRY_AFTER_SECONDS = 30


def _require_graph(request: Request, request_id: str):
    graph = getattr(request.app.state, "graph", None)
    if graph is None:
        log.error("graph_unavailable", request_id=request_id)
        raise HTTPException(
            status_code=503, detail="Estimation graph is not available."
        )
    return graph


def _failure(exc: Exception, request_id: str, event: str, detail: str) -> HTTPException:
    """Map a graph failure to HTTP without leaking provider details."""
    log.error(
        event,
        request_id=request_id,
        error_type=type(exc).__name__,
        error=str(exc)[:300],
    )
    if isinstance(exc, CircuitOpenError) or is_transient(exc):
        return HTTPException(
            status_code=503,
            detail=f"{detail} A dependency is temporarily unavailable; retry shortly.",
            headers={"Retry-After": str(_RETRY_AFTER_SECONDS)},
        )
    return HTTPException(status_code=502, detail=detail)


def _pending_gate(estimation_id: str, interrupts) -> PendingGate | None:
    if not interrupts:
        return None
    value = interrupts[0].value or {}
    return PendingGate(
        gate=value.get("gate", "unknown"),
        estimation_id=estimation_id,
        payload={k: v for k, v in value.items() if k not in ("gate", "estimation_id")},
    )


def _response(estimation_id: str, values: dict, interrupts) -> GraphEstimateResponse:
    gate = _pending_gate(estimation_id, interrupts)
    return GraphEstimateResponse(
        estimation_id=estimation_id,
        state="paused" if gate else "completed",
        pending_gate=gate,
        status=values.get("status") or "needs_review",
        estimate=values.get("estimate"),
        requirements=values.get("requirements") or [],
        components=values.get("components") or [],
        budget_matches=values.get("budget_matches") or [],
        errors=values.get("errors") or [],
        review_decision=values.get("review_decision"),
    )


@router.post(
    "/graph",
    response_model=GraphEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("10/minute")
async def estimate_graph(
    request: Request, payload: GraphEstimateRequest
) -> GraphEstimateResponse:
    """Run the estimation graph over a transcript; returns estimate + status."""
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)

    estimation_id = payload.estimation_id or str(uuid4())
    try:
        with log_stage("graph_estimate", request_id, estimation_id=estimation_id):
            result = await run_graph(
                graph, transcript=payload.transcript, estimation_id=estimation_id
            )
    except Exception as exc:
        raise _failure(
            exc, request_id, "graph_estimate_failed", "Failed to produce an estimate."
        ) from exc

    return _response(estimation_id, result, result.get("__interrupt__"))


@router.post(
    "/graph/{estimation_id}/resume",
    response_model=GraphEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("10/minute")
async def resume_estimate_graph(
    request: Request, estimation_id: str, payload: GraphResumeRequest
) -> GraphEstimateResponse:
    """Resume a run paused at a human gate with the reviewer's decision."""
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)

    # Only a run that is actually paused can be resumed (also blocks double-submits).
    snapshot = await graph.aget_state(run_config(estimation_id))
    if not snapshot.next:
        raise HTTPException(
            status_code=409,
            detail="No pending human gate for this estimation_id "
            "(already completed or unknown).",
        )

    try:
        with log_stage("graph_estimate_resume", request_id, estimation_id=estimation_id):
            result = await resume_graph(
                graph,
                estimation_id=estimation_id,
                decision=payload.model_dump(exclude_none=True),
            )
    except Exception as exc:
        raise _failure(
            exc, request_id, "graph_estimate_resume_failed", "Failed to resume the estimate."
        ) from exc

    return _response(estimation_id, result, result.get("__interrupt__"))


@router.get(
    "/graph/{estimation_id}/state",
    response_model=GraphEstimateResponse,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("60/minute")
async def graph_state(request: Request, estimation_id: str) -> GraphEstimateResponse:
    """Read the current snapshot of a run (pending gate + artifacts)."""
    request_id = get_request_id(request)
    graph = _require_graph(request, request_id)
    snapshot = await graph.aget_state(run_config(estimation_id))
    if not snapshot.created_at and not snapshot.values:
        raise HTTPException(status_code=404, detail="Unknown estimation_id.")
    return _response(
        estimation_id, snapshot.values or {}, getattr(snapshot, "interrupts", None)
    )
