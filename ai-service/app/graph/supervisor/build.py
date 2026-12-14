"""Build the supervisor's star-shaped StateGraph with runtime Command handovers."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.config import get_settings
from app.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    competitive_estimate_generator,
    estimate_generator,
    persistence_agent,
    requesting_persistence,
    requirements_extractor,
)
from app.graph.supervisor.gate import human_review_gate
from app.graph.supervisor.sandbox import verify_tool_grants
from app.graph.supervisor.state import SupervisorState
from app.graph.supervisor.supervisor import supervisor

AGENT_NODES = {
    "requirements_extractor": requirements_extractor,
    "budget_searcher": budget_searcher,
    "estimate_generator": estimate_generator,
    "coherence_validator": coherence_validator,
}


def build_supervisor_graph(
    checkpointer=None, *, competitive: bool = False, sandboxed: bool = False
):
    """Compile the supervisor graph, optionally backed by a LangGraph checkpointer.

    ``competitive`` swaps the ``estimate_generator`` body for the conservative-vs-
    aggressive competition; the node name stays the same so routing is unchanged.
    ``sandboxed`` queues an irreversible save after validation (forcing the review
    gate to pause) and appends ``human_review_gate -> persistence_agent -> END``.
    """
    # An inconsistent grant table fails the build, never a runtime tool call.
    verify_tool_grants()

    # Local copy so the module-level table (patched by tests/runner) is never mutated.
    agent_nodes = dict(AGENT_NODES)
    if competitive:
        agent_nodes["estimate_generator"] = competitive_estimate_generator
    if sandboxed:
        agent_nodes["coherence_validator"] = requesting_persistence(
            agent_nodes["coherence_validator"]
        )

    builder = StateGraph(SupervisorState)
    builder.add_node(
        "supervisor",
        supervisor,
        destinations=(*AGENT_NODES, "human_review_gate", END),
    )
    for name, node in agent_nodes.items():
        builder.add_node(name, node)
        builder.add_edge(name, "supervisor")

    builder.add_node("human_review_gate", human_review_gate)
    builder.add_edge(START, "supervisor")
    if sandboxed:
        builder.add_node("persistence_agent", persistence_agent)
        builder.add_edge("human_review_gate", "persistence_agent")
        builder.add_edge("persistence_agent", END)
    else:
        builder.add_edge("human_review_gate", END)
    return builder.compile(checkpointer=checkpointer)


def supervisor_run_config(estimation_id: str) -> dict:
    """Namespace checkpoint threads so supervisor and linear graph runs cannot collide."""
    return {
        "configurable": {"thread_id": f"s14:{estimation_id}"},
        "max_concurrency": get_settings().GRAPH_SEARCH_MAX_CONCURRENCY,
    }
