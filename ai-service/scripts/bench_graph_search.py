#!/usr/bin/env python3
"""Benchmark the search stage of the estimation graph: sequential vs parallel fan-out.

Runs the REAL compiled graph (``app/graph``) with a scripted LLM (instant) so the only
time that differs between the two modes is the per-component retrieval:

* default: the retrieval is a stub that sleeps ``--latency-ms`` per component, which
  isolates the effect of the fan-out (sequential ≈ N × latency, parallel ≈ latency,
  bounded by ``GRAPH_SEARCH_MAX_CONCURRENCY``).
* ``--real``: uses the real ``retrieve()`` pipeline (needs Postgres + ``OPENAI_API_KEY``
  for the query embeddings); the LLM nodes stay scripted.

Prints p50/p95 of the end-to-end graph wall time per mode and component count (with the
scripted LLM, the retrieval is what dominates it) and the speed-up vs sequential.

Examples::

    uv run python scripts/bench_graph_search.py
    uv run python scripts/bench_graph_search.py --components 3 6 12 --latency-ms 400 --runs 10
    uv run python scripts/bench_graph_search.py --real --components 3 6
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from langgraph.checkpoint.memory import MemorySaver

from app.graph import nodes
from app.graph.build import build_graph, run_graph
from app.graph.schemas import (
    ComponentClassification,
    ComponentEstimate,
    ComponentModel,
    ConsolidatedEstimate,
    RequirementsExtraction,
)

TRANSCRIPT = "We need a logistics platform with many integrations. " * 5


class _ScriptedWrapper:
    def __init__(self, n: int) -> None:
        names = [f"Component {i}" for i in range(n)]
        self._outputs = {
            RequirementsExtraction: RequirementsExtraction(requirements=names),
            ComponentClassification: ComponentClassification(
                components=[ComponentModel(name=x, category="backend") for x in names]
            ),
            ConsolidatedEstimate: ConsolidatedEstimate(
                components=[
                    ComponentEstimate(name=x, engineer_days=10, rationale="bench")
                    for x in names
                ],
                total_engineer_days=10 * n,
                reasoning="bench",
            ),
        }

    def complete_structured(self, *, response_model, **kwargs):
        return self._outputs[response_model], {"model": "scripted"}


def _stub_backend_factory(latency_s: float):
    def _make(*_a, **_k):
        async def _backend(query, sectors):
            await asyncio.sleep(latency_s)
            return [{"budget_id": "B", "estimated_hours": 80, "distance": 0.1}]

        return _backend

    return _make


def _pct(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


async def _time_once(parallel: bool, run_id: str) -> float:
    graph = build_graph(MemorySaver(), search_parallel=parallel)
    started = time.perf_counter()
    await run_graph(graph, transcript=TRANSCRIPT, estimation_id=run_id)
    return (time.perf_counter() - started) * 1000


async def _main_async(args: argparse.Namespace) -> None:
    import app.dependencies as deps

    if not args.real:
        nodes.make_retrieval_backend = _stub_backend_factory(args.latency_ms / 1000)
    source = "real retrieve()" if args.real else f"stub {args.latency_ms:.0f} ms/component"
    print(
        f"{'components':>10} {'mode':<11} {'p50 ms':>9} {'p95 ms':>9} {'speed-up':>9}"
        f"   ({source}, {args.runs} runs)"
    )
    for n in args.components:
        deps.get_llm_wrapper = lambda n=n: _ScriptedWrapper(n)
        results: dict[str, list[float]] = {}
        for mode, parallel in (("sequential", False), ("parallel", True)):
            results[mode] = [
                await _time_once(parallel, f"bench-{mode}-{n}-{i}")
                for i in range(args.runs)
            ]
        base = statistics.median(results["sequential"])
        for mode, samples in results.items():
            p50 = statistics.median(samples)
            print(
                f"{n:>10} {mode:<11} {p50:>9.0f} {_pct(samples, 0.95):>9.0f} "
                f"{base / p50:>8.1f}x"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--components", type=int, nargs="+", default=[3, 6, 12])
    parser.add_argument("--latency-ms", type=float, default=300.0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--real", action="store_true", help="Use the real retrieval.")
    asyncio.run(_main_async(parser.parse_args()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
