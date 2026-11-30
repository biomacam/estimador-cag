"""Wire and compile the estimation graph.

Five nodes, sequential::

    START → extract_requirements → classify_components → search_budgets
          → generate_estimate → validate_and_consolidate → (conditional) → END

The exit from ``validate_and_consolidate`` is a CONDITIONAL edge:
``route_on_status`` reads the ``status`` the validation node set and routes
``"validated"`` vs ``"needs_review"``. Both terminate at END today; the explicit
branch is the seam for retry / fallback / human-in-the-loop paths. Replace it with
``builder.add_edge("validate_and_consolidate", END)`` for the plain linear form.
"""

from __future__ import annotations

import logfire
from langgraph.graph import END, START, StateGraph

from app.graph.nodes import (
    classify_components,
    extract_requirements,
    generate_estimate,
    search_budgets,
    validate_and_consolidate,
)
from app.graph.state import EstimationState


def route_on_status(state: EstimationState) -> str:
    """Conditional-edge router: branch on the validation ``status``."""
    return "needs_review" if state.get("status") == "needs_review" else "validated"


def build_graph(checkpointer=None):
    """Build and compile the estimation graph.

    ``checkpointer`` persists state per ``thread_id`` (``AsyncPostgresSaver`` in the
    app, ``MemorySaver`` in tests). ``None`` compiles a runnable but non-resumable
    graph.
    """
    builder = StateGraph(EstimationState)

    builder.add_node("extract_requirements", extract_requirements)
    builder.add_node("classify_components", classify_components)
    builder.add_node("search_budgets", search_budgets)
    builder.add_node("generate_estimate", generate_estimate)
    builder.add_node("validate_and_consolidate", validate_and_consolidate)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    builder.add_edge("classify_components", "search_budgets")
    builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")
    builder.add_conditional_edges(
        "validate_and_consolidate",
        route_on_status,
        {"validated": END, "needs_review": END},
    )

    return builder.compile(checkpointer=checkpointer)


async def run_graph(graph, *, transcript: str, estimation_id: str) -> dict:
    """Run one estimation and return the terminal state.

    ``estimation_id`` is the checkpointer ``thread_id``, so the run is persisted
    under it. The ``estimation graph`` span is the parent of the five node spans:
    nested in the HTTP request span when called from the API, and the root of
    the trace when called from a script.
    """
    config = {"configurable": {"thread_id": estimation_id}}
    with logfire.span(
        "estimation graph {estimation_id}", estimation_id=estimation_id
    ) as span:
        state = await graph.ainvoke(
            {"transcript": transcript, "estimation_id": estimation_id}, config
        )
        span.set_attribute("status", state.get("status"))
        return state
