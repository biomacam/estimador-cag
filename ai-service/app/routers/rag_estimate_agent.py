"""``POST /v1/estimate/agent/{structure,hours}`` — the two-phase agent over HTTP.

* ``/structure`` (phase 1) — the agent decomposes the structured brief into the
  module→task tree. Returns the same ``GenerateResult`` as
  ``/v1/estimate/stages/generate`` (every line ungrounded, no hours) plus the
  agent's trace, so a human can review/edit the tree before hours.
* ``/hours`` (phase 2, HYBRID) — the deterministic per-task consensus runs first
  and the agent only re-searches the tasks it could not ground. Returns a
  ``TaskHoursResult`` plus the recovery trace.

Thin transport, same posture as the sibling RAG routers: validation in the
request schema (422), ``ESTIMATE_API_KEY`` auth (401), rate limiting (429),
loop/LLM failures → 502. The agent drives the raw async Responses API, so a
missing async OpenAI client (or embedder, for hours) is a 500 misconfiguration.
The agentic + RAG composition lives in ``app.services.agent_estimation``.
"""

from __future__ import annotations

import structlog
from fastapi import APIRouter, Depends, HTTPException, Request

from app.config import get_settings
from app.dependencies import get_async_openai_client, get_embedder
from app.rag.observability import get_request_id, log_stage
from app.rag.rate_limiting import limiter
from app.rag.schemas import (
    AgentHoursRequest,
    AgentStructureRequest,
    GenerateResult,
    TaskHoursResult,
)
from app.rag.security import require_estimate_key
from app.services.agent_estimation import (
    agent_estimate_task_hours,
    agent_propose_structure,
)

log = structlog.get_logger()

router = APIRouter(prefix="/v1/estimate/agent", tags=["estimate-agent"])


def _require_async_client():
    client = get_async_openai_client()
    if client is None:
        log.error("agent_failed", reason="async_openai_client_unavailable")
        raise HTTPException(status_code=500, detail="OpenAI client is not available.")
    return client


@router.post(
    "/structure",
    response_model=GenerateResult,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("15/minute")
async def structure(request: Request, payload: AgentStructureRequest) -> GenerateResult:
    """Phase 1 — the agent proposes the module→task structure for the brief."""
    request_id = get_request_id(request)
    settings = get_settings()
    client = _require_async_client()
    try:
        with log_stage("agent_structure", request_id):
            return await agent_propose_structure(
                payload.query,
                client=client,
                model=payload.model or settings.AGENT_MODEL,
                reasoning_effort=payload.reasoning_effort
                or settings.AGENT_REASONING_EFFORT,
                persona=payload.persona,
            )
    except Exception as exc:
        log.error(
            "agent_failed",
            stage="structure",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(
            status_code=502, detail="Failed to propose the structure."
        ) from exc


@router.post(
    "/hours",
    response_model=TaskHoursResult,
    dependencies=[Depends(require_estimate_key)],
)
@limiter.limit("15/minute")
async def hours(request: Request, payload: AgentHoursRequest) -> TaskHoursResult:
    """Phase 2 — deterministic hours, then agent recovery on the flagged tasks.

    ``search_top_k`` / ``search_distance_threshold`` left null fall back to
    ``TASK_HOURS_*`` (deterministic pass) and ``AGENT_SEARCH_*`` (agent searches).
    """
    request_id = get_request_id(request)
    settings = get_settings()
    client = _require_async_client()
    if get_embedder() is None:
        log.error("agent_failed", stage="hours", reason="embedder_unavailable")
        raise HTTPException(
            status_code=500, detail="Embedding service is not available."
        )

    task_count = sum(len(m.tasks) for m in payload.modules)
    try:
        with log_stage("agent_hours", request_id, tasks=task_count):
            return await agent_estimate_task_hours(
                payload.modules,
                client=client,
                model=payload.model or settings.AGENT_MODEL,
                reasoning_effort=payload.reasoning_effort
                or settings.AGENT_REASONING_EFFORT,
                max_iterations=payload.max_iterations or settings.AGENT_MAX_ITERATIONS,
                top_k=payload.search_top_k,
                distance_threshold=payload.search_distance_threshold,
                persona=payload.persona,
            )
    except Exception as exc:
        log.error(
            "agent_failed",
            stage="hours",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise HTTPException(
            status_code=502, detail="Failed to estimate task hours."
        ) from exc
