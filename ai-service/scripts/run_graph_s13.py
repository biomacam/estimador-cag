#!/usr/bin/env python3
"""Run the estimation graph over a transcript, end to end.

Drives the compiled LangGraph ``StateGraph`` (``app/graph``)::

    extract_requirements → classify_components
      → search_component ×N (parallel fan-out; --sequential = search_budgets)
      → generate_estimate → validate_and_consolidate → [human_review with --hitl]

and prints the terminal state (requirements → components → budget matches →
estimate → status).

* By default the checkpointer is the project Postgres (``DATABASE_URL``); pass
  ``--memory`` for an in-process ``MemorySaver`` instead.
* ``--stub`` swaps the real retrieval for the offline reference stub
  (``exercises/session-12/reference_retrieval.py``) so ``search_budgets`` needs no
  database. The LLM nodes still need ``OPENAI_API_KEY``.
* Set ``LOGFIRE_TOKEN`` (``.env`` or environment) to export the trace to Pydantic
  Logfire: one root span, the ``estimation graph`` span and one span per node.
  The script prints the ``trace_id`` to find it in the Logfire UI.

Examples::

    uv run python scripts/run_graph_s13.py --memory --stub
    docker compose exec ai-service python scripts/run_graph_s13.py --out run.txt
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import os
import sys
from pathlib import Path

import logfire
from opentelemetry import trace

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.graph.build import build_graph, resume_graph, run_graph
from app.graph.observability import configure_logfire

DEFAULT_TRANSCRIPT = (
    REPO_ROOT / "exercises" / "session-12" / "sample_transcript_complex.txt"
)
STUB_PATH = REPO_ROOT / "exercises" / "session-12" / "reference_retrieval.py"


def _install_stub_backend() -> None:
    """Point the nodes' retrieval factory at the offline reference stub."""
    spec = importlib.util.spec_from_file_location(
        "graph_reference_retrieval", STUB_PATH
    )
    if spec is None or spec.loader is None:
        raise SystemExit(f"Could not load stub retrieval from {STUB_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def _stub_backend(query: str, sectors: list[str] | None) -> list[dict]:
        filters = {"sectors": sectors, "component_type": None} if sectors else None
        return module.search_budgets_stub(query, filters)

    from app.graph import nodes

    nodes.make_retrieval_backend = lambda *a, **k: _stub_backend


def _render(state: dict) -> str:
    lines = [
        "=" * 78,
        "ESTIMATION GRAPH RUN",
        "=" * 78,
        f"estimation_id : {state.get('estimation_id')}",
        f"status        : {state.get('status')}",
        "",
        "REQUIREMENTS",
    ]
    lines += [f"  - {r}" for r in state.get("requirements") or []]

    lines += ["", "COMPONENTS"]
    lines += [
        f"  - {c['name']} [{c['category']}]" for c in state.get("components") or []
    ]

    lines += ["", "BUDGET MATCHES (accumulator field)"]
    matches = state.get("budget_matches") or []
    lines += [
        f"  - {m['component']}: {m['amount']:.0f}h "
        f"(ref {m['reference_budget_id']}, distance {m['distance']})"
        for m in matches
    ]
    lines.append(f"  ({len(matches)} matches total)")

    lines += ["", "ESTIMATE"]
    estimate = state.get("estimate") or {}
    for c in estimate.get("components") or []:
        days = c.get("engineer_days")
        days_text = f"{days}d" if days is not None else "unbudgeted"
        lines.append(f"  - {c['name']}: {days_text} — {c.get('rationale', '')}")
    lines.append(
        f"  TOTAL: {estimate.get('total_engineer_days')}d "
        f"(confidence {estimate.get('confidence')})"
    )

    errors = state.get("errors") or []
    if errors:
        lines += ["", "ERRORS / ISSUES"] + [f"  - {e}" for e in errors]
    return "\n".join(lines)


async def _run(graph, transcript: str, estimation_id: str) -> tuple[dict, str]:
    """Run the graph inside a root span; returns the state and the trace id.

    A run paused at the human gate (``--hitl``) is auto-approved so the script
    always reaches the end.
    """
    with logfire.span("run_graph_s13 {estimation_id}", estimation_id=estimation_id):
        trace_id = format(trace.get_current_span().get_span_context().trace_id, "032x")
        state = await run_graph(
            graph, transcript=transcript, estimation_id=estimation_id
        )
        if state.get("__interrupt__"):
            gate = state["__interrupt__"][0].value
            print(f"paused at human gate {gate['gate']!r}; auto-approving…")
            state = await resume_graph(
                graph,
                estimation_id=estimation_id,
                decision={"validated": True, "comment": "auto-approved by run_graph_s13"},
            )
    return state, trace_id


async def _main_async(args: argparse.Namespace) -> int:
    transcript_path = Path(args.transcript)
    if not transcript_path.is_file():
        print(f"ERROR: transcript not found: {transcript_path}", file=sys.stderr)
        return 1
    transcript = transcript_path.read_text(encoding="utf-8")
    estimation_id = args.estimation_id or f"graph-{transcript_path.stem}"

    configured = configure_logfire()
    if args.stub:
        _install_stub_backend()

    graph_opts = {
        "search_parallel": False if args.sequential else None,
        "hitl": True if args.hitl else None,
    }
    print(f"transcript    : {transcript_path}")
    print(f"checkpointer  : {'MemorySaver' if args.memory else 'AsyncPostgresSaver'}")
    print(f"retrieval     : {'stub (offline)' if args.stub else 'real retrieve()'}")
    print(f"search        : {'sequential' if args.sequential else 'per GRAPH_SEARCH_PARALLEL'}")
    print(f"estimation_id : {estimation_id}\n")

    if args.memory:
        from langgraph.checkpoint.memory import MemorySaver

        state, trace_id = await _run(
            build_graph(MemorySaver(), **graph_opts), transcript, estimation_id
        )
    else:
        from app.graph.checkpointer import open_checkpointer

        async with open_checkpointer() as checkpointer:
            state, trace_id = await _run(
                build_graph(checkpointer, **graph_opts), transcript, estimation_id
            )
    logfire.force_flush()

    exported = configured and bool(
        get_settings().LOGFIRE_TOKEN or os.environ.get("LOGFIRE_TOKEN")
    )
    rendered = _render(state)
    print(rendered)
    print(
        f"\nlogfire trace_id: {trace_id} ({'exported' if exported else 'not exported: no LOGFIRE_TOKEN'})"
    )
    if args.out:
        Path(args.out).write_text(rendered + "\n", encoding="utf-8")
        print(f"\n(run written to {args.out})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the LangGraph estimation graph.")
    parser.add_argument(
        "--transcript",
        default=str(DEFAULT_TRANSCRIPT),
        help="Path to a meeting transcript .txt (default: the complex sample).",
    )
    parser.add_argument(
        "--estimation-id", help="Checkpointer thread_id (default derived)."
    )
    parser.add_argument(
        "--memory", action="store_true", help="Use a MemorySaver instead of Postgres."
    )
    parser.add_argument(
        "--stub",
        action="store_true",
        help="Use the offline retrieval stub (no database).",
    )
    parser.add_argument("--out", help="Write the rendered run to this file.")
    parser.add_argument(
        "--sequential",
        action="store_true",
        help="Search the components one after another (GRAPH_SEARCH_PARALLEL=false).",
    )
    parser.add_argument(
        "--hitl",
        action="store_true",
        help="Enable the human gate for needs_review runs (auto-approved here).",
    )
    args = parser.parse_args()
    # Async psycopg (the Postgres checkpointer) cannot run on Windows' default Proactor loop.
    loop_factory = asyncio.SelectorEventLoop if sys.platform == "win32" else None
    return asyncio.run(_main_async(args), loop_factory=loop_factory)


if __name__ == "__main__":
    raise SystemExit(main())
