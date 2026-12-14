"""Two-stage synthesis of the per-task hours.

The per-task hours estimator (:mod:`app.rag.task_hours`) averages the nearest
historical tasks into one weighted-consensus number. That is right when the
neighbours agree and misleading when they do not (40h vs 90h → a confident-looking
65h). Synthesis makes the disagreement first-class:

* Stage 1 — DETERMINISTIC anchor: the consensus + dispersion already computed by
  ``task_hours``.
* Stage 2 — only when the dispersion crosses the contradiction threshold, emit an
  :class:`HourRange` (low..high) with a reason naming the conflict. An optional
  cheap LLM phrases the reason; the deterministic fallback (neighbour min/max + a
  templated reason) always works offline.

The point ``estimated_hours`` is left untouched; the range travels alongside it.
"""

from __future__ import annotations

import asyncio

import structlog
from pydantic import BaseModel, Field

from app.rag.schemas import HourRange, TaskNeighbor

log = structlog.get_logger()

_REASON_SYSTEM_PROMPT = (
    "You are an estimation analyst. The historical analogs for a task disagree "
    "on effort. Given the low and high hour figures and the analog snippets, write "
    "ONE short sentence explaining the most likely reason for the spread (e.g. a "
    "scope or integration difference), so a human can resolve it. Do not change the "
    "numbers; only explain the disagreement."
)


class _Reason(BaseModel):
    reason: str = Field(description="One-sentence explanation of the hour spread.")


def is_contradiction(dispersion: float | None, threshold: float) -> bool:
    """True when the neighbour spread crosses the contradiction threshold."""
    return dispersion is not None and dispersion > threshold


def _deterministic_range(neighbors: list[TaskNeighbor]) -> HourRange:
    hours = sorted(n.estimated_hours for n in neighbors)
    low, high = hours[0], hours[-1]
    return HourRange(
        low=low,
        high=high,
        reason=(
            f"historical sources disagree ({low}h vs {high}h across "
            f"{len(neighbors)} analogs); estimate depends on scope not yet pinned down"
        ),
    )


async def synthesize_range(
    neighbors: list[TaskNeighbor],
    dispersion: float | None,
    *,
    threshold: float,
    use_llm: bool = False,
    model: str | None = None,
) -> HourRange | None:
    """Return an :class:`HourRange` when the neighbours contradict, else ``None``.

    Deterministic by default; with ``use_llm=True`` (and a ``model``) a cheap model
    phrases the reason, degrading to the deterministic reason on any failure.
    """
    if not neighbors or not is_contradiction(dispersion, threshold):
        return None

    base = _deterministic_range(neighbors)
    if not use_llm or not model:
        return base

    from app.dependencies import get_llm_wrapper

    snippets = "; ".join(
        f"{n.estimated_hours}h (dist {n.distance:.2f})" for n in neighbors
    )
    user_message = (
        f"Task analogs range from {base.low}h to {base.high}h. Analogs: {snippets}.\n"
        "Explain the disagreement in one sentence."
    )
    try:
        reason, _meta = await asyncio.to_thread(
            get_llm_wrapper().complete_structured,
            system_prompt=_REASON_SYSTEM_PROMPT,
            user_message=user_message,
            response_model=_Reason,
            model_override=model,
        )
        return HourRange(low=base.low, high=base.high, reason=reason.reason)
    except Exception as exc:  # noqa: BLE001 — the deterministic range is the floor.
        log.warning("synthesis_reason_failed", error=str(exc)[:200])
        return base
