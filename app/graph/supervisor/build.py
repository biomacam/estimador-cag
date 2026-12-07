"""Build the supervisor's star-shaped StateGraph with runtime Command handovers."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    estimate_generator,
    requirements_extractor,
)
from app.graph.supervisor.gate import human_review_gate
from app.graph.supervisor.state import SupervisorState
from app.graph.supervisor.supervisor import supervisor

AGENT_NODES = {
    "requirements_extractor": requirements_extractor,
    "budget_searcher": budget_searcher,
    "estimate_generator": estimate_generator,
    "coherence_validator": coherence_validator,
}


def build_supervisor_graph(checkpointer=None):
    """Compile the supervisor graph, optionally backed by a LangGraph checkpointer."""
    builder = StateGraph(SupervisorState)
    builder.add_node(
        "supervisor",
        supervisor,
        destinations=(*AGENT_NODES, "human_review_gate", END),
    )
    for name, node in AGENT_NODES.items():
        builder.add_node(name, node)
        builder.add_edge(name, "supervisor")

    builder.add_node("human_review_gate", human_review_gate)
    builder.add_edge(START, "supervisor")
    builder.add_edge("human_review_gate", END)
    return builder.compile(checkpointer=checkpointer)


def supervisor_run_config(estimation_id: str) -> dict:
    """Namespace checkpoint threads so supervisor and linear graph runs cannot collide."""
    return {
        "configurable": {"thread_id": f"s14:{estimation_id}"},
        "max_concurrency": get_settings().GRAPH_SEARCH_MAX_CONCURRENCY,
    }
