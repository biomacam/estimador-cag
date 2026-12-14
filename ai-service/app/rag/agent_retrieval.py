"""Retrieval backend for the two-phase agent's ``search_budgets`` tool.

Wraps the RAG ``retrieve()`` pipeline over the ``historical_task`` chunks (the ones
carrying the per-task engineer-hours the recovery agent needs). The closure takes
plain ``(query, sectors)`` so the agentic loop only depends on a structural
callable type and receives it injected by the conductor
(``app.services.agent_estimation``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

from app.config import get_settings
from app.rag.retrieval.pipeline import retrieve
from app.rag.task_hours import HISTORICAL_TASK_CHUNK_TYPE

CONTENT_PREVIEW_CHARS = 160

TaskRetrievalBackend = Callable[
    [str, list[str] | None], Awaitable[list[dict[str, Any]]]
]


def make_retrieval_backend(
    top_k: int | None = None,
    distance_threshold: float | None = None,
) -> TaskRetrievalBackend:
    """Build a ``(query, sectors) -> items`` backend over the real retrieval pipeline.

    ``top_k`` / ``distance_threshold`` fall back to ``AGENT_SEARCH_TOP_K`` /
    ``AGENT_SEARCH_DISTANCE_THRESHOLD`` when ``None``.
    """

    async def _backend(query: str, sectors: list[str] | None) -> list[dict[str, Any]]:
        from app.dependencies import get_embedder

        embedder = get_embedder()
        if embedder is None:
            raise RuntimeError(
                "Embedding service is not available (no OPENAI_API_KEY)."
            )

        settings = get_settings()
        query_embedding = await asyncio.to_thread(embedder.embed_one, query)
        result = await retrieve(
            query_embedding=query_embedding,
            query_text=query,
            chunk_types=[HISTORICAL_TASK_CHUNK_TYPE],
            top_k=top_k if top_k is not None else settings.AGENT_SEARCH_TOP_K,
            distance_threshold=(
                distance_threshold
                if distance_threshold is not None
                else settings.AGENT_SEARCH_DISTANCE_THRESHOLD
            ),
            sectors=sectors,
        )
        return [
            {
                "id": chunk.id,
                "content_preview": " ".join(chunk.content.split())[
                    :CONTENT_PREVIEW_CHARS
                ],
                "sector": chunk.sector,
                "budget_id": chunk.budget_id,
                "estimated_hours": chunk.estimated_hours,
                "distance": round(chunk.distance, 4),
            }
            for chunk in result.chunks
        ]

    return _backend
