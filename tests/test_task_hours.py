"""Unit tests for per-task hours (consensus + estimate_one/estimate_all) and synthesis.

The consensus and the synthesis range are pure functions tested directly;
``estimate_one`` / ``estimate_all`` run with the embedder and ``retrieve`` stubbed.
"""

from __future__ import annotations

import asyncio
import statistics

import pytest

import app.rag.task_hours as th
from app.rag.schemas import (
    RetrievalResult,
    RetrievedChunk,
    TaskHoursModuleInput,
    TaskNeighbor,
)
from app.rag.synthesis import synthesize_range


def _chunk(cid: int, hours: int | None, distance: float) -> RetrievedChunk:
    return RetrievedChunk(
        id=cid,
        content=f"historical task ~{hours}h",
        sector="finance",
        project_year=2024,
        chunk_type="historical_task",
        distance=distance,
        budget_id="TASK-2024-0001",
        estimated_hours=hours,
    )


# --- pure consensus math ---------------------------------------------------


def test_consensus_single_neighbor_uses_its_hours():
    hours, reliability, dispersion = th.distance_weighted_consensus([(40, 0.05)])
    assert hours == 40
    assert dispersion == 0.0
    assert reliability == pytest.approx(0.95, abs=0.01)


def test_consensus_weights_closest_neighbor_more():
    hours, _reliability, _dispersion = th.distance_weighted_consensus(
        [(30, 0.4), (50, 0.02)]
    )
    assert hours > 45


def test_consensus_high_dispersion_lowers_reliability():
    tight = th.distance_weighted_consensus([(40, 0.1), (42, 0.1)])[1]
    spread = th.distance_weighted_consensus([(10, 0.1), (90, 0.1)])[1]
    assert spread < tight


# --- synthesis -------------------------------------------------------------


def _neighbors(hours: list[int]) -> list[TaskNeighbor]:
    return [
        TaskNeighbor(source_id=i, estimated_hours=h, distance=0.2 + i * 0.02)
        for i, h in enumerate(hours)
    ]


def _dispersion(hours: list[int]) -> float:
    return statistics.pstdev(hours) / statistics.fmean(hours)


def test_synthesis_emits_range_only_when_sources_contradict():
    conflict = asyncio.run(
        synthesize_range(_neighbors([40, 90]), _dispersion([40, 90]), threshold=0.35)
    )
    agree = asyncio.run(
        synthesize_range(
            _neighbors([50, 52, 48]), _dispersion([50, 52, 48]), threshold=0.35
        )
    )

    assert conflict is not None
    assert (conflict.low, conflict.high) == (40, 90)
    assert "40h" in conflict.reason and "90h" in conflict.reason
    assert agree is None


# --- estimate_one / estimate_all --------------------------------------------


@pytest.fixture
def stub_embedder(monkeypatch):
    import app.dependencies as deps

    monkeypatch.setattr(
        deps,
        "get_embedder",
        lambda: type("E", (), {"embed_one": staticmethod(lambda t: [0.0] * 1536)})(),
    )


@pytest.fixture
def stub_runtime(monkeypatch):
    import app.dependencies as deps

    runtime = type(
        "RT",
        (),
        {
            "effective_search_mode": lambda self: "hybrid",
            "effective_rerank": lambda self: True,
        },
    )()
    monkeypatch.setattr(deps, "get_runtime_retrieval_config", lambda: runtime)


def test_estimate_one_match_filters_to_historical_tasks(monkeypatch, stub_embedder):
    async def fake_retrieve(**kwargs):
        assert kwargs["chunk_types"] == ["historical_task"]
        return RetrievalResult(
            chunks=[_chunk(1, 40, 0.1), _chunk(2, 48, 0.2)],
            low_confidence=False,
            candidates_evaluated=5,
        )

    monkeypatch.setattr(th, "retrieve", fake_retrieve)
    est = asyncio.run(
        th.estimate_one("Payments", "Gateway", "PSP", top_k=5, distance_threshold=0.45)
    )

    assert est.has_match is True
    assert 40 <= est.estimated_hours <= 48
    assert 0.0 <= est.reliability <= 1.0
    assert [n.source_id for n in est.neighbors] == [1, 2]


def test_estimate_one_without_usable_neighbors_has_no_hours(monkeypatch, stub_embedder):
    async def fake_retrieve(**kwargs):
        # A chunk without recorded hours is not a usable neighbour.
        return RetrievalResult(
            chunks=[_chunk(1, None, 0.1)], low_confidence=False, candidates_evaluated=7
        )

    monkeypatch.setattr(th, "retrieve", fake_retrieve)
    est = asyncio.run(
        th.estimate_one("Quantum", "Teleporter", None, top_k=5, distance_threshold=0.45)
    )

    assert est.has_match is False
    assert est.estimated_hours is None
    assert est.neighbors == []


def test_estimate_all_preserves_task_order(monkeypatch, stub_embedder, stub_runtime):
    async def fake_retrieve(**kwargs):
        assert kwargs["search_mode"] == "hybrid" and kwargs["rerank"] is True
        return RetrievalResult(
            chunks=[_chunk(1, 24, 0.15)], low_confidence=False, candidates_evaluated=3
        )

    monkeypatch.setattr(th, "retrieve", fake_retrieve)
    modules = [
        TaskHoursModuleInput(name="Auth", tasks=[{"name": "Login"}, {"name": "RBAC"}]),
        TaskHoursModuleInput(name="Payments", tasks=[{"name": "Gateway"}]),
    ]
    result = asyncio.run(th.estimate_all(modules, top_k=5, distance_threshold=0.45))

    assert [t.task for t in result.tasks] == ["Login", "RBAC", "Gateway"]
    assert all(t.estimated_hours == 24 for t in result.tasks)
