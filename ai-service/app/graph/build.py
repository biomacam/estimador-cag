"""Wire and compile the estimation graph.

Default topology (``GRAPH_SEARCH_PARALLEL=true``)::

    START → extract_requirements → classify_components
          ─Send fan-out, one branch per component─▶ search_component ×N
          ─join─▶ generate_estimate → validate_and_consolidate → (conditional)
          → END | human_review (HITL) → END

With ``GRAPH_SEARCH_PARALLEL=false`` the fan-out collapses to the sequential
``search_budgets`` node (baseline / rollback). The fan-out is a conditional edge that
emits one ``Send`` per component (``max_concurrency`` bounds how many run at once);
``generate_estimate`` is the implicit join.

Resilience is declared per node: a ``RetryPolicy`` (exponential backoff + jitter on
transient errors), a per-attempt timeout and an ``error_handler`` fallback that runs
once retries are exhausted (fallback model → deterministic estimate; a failed search
branch becomes a soft failure in ``errors``).

The exit from ``validate_and_consolidate`` is a CONDITIONAL edge: ``route_on_status``
routes ``"validated"`` vs ``"needs_review"``. ``validated`` always ends; with
``GRAPH_HITL_ENABLED`` a ``needs_review`` run pauses at ``human_review``
(``interrupt()``) until a human resumes it with ``Command(resume=...)``. A
checkpointer is REQUIRED for that pause to be resumable.
"""

from __future__ import annotations

import logfire
from langgraph.errors import NodeError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from app.config import get_settings
from app.graph.nodes import (
    classify_components,
    classify_components_fallback,
    extract_requirements,
    extract_requirements_fallback,
    generate_estimate,
    generate_estimate_fallback,
    human_review,
    search_budgets,
    search_component,
    search_component_fallback,
    validate_and_consolidate,
)
from app.graph.resilience import node_timeout, retry_policy
from app.graph.state import EstimationState


def route_on_status(state: EstimationState) -> str:
    """Conditional-edge router: branch on the validation ``status``."""
    return "needs_review" if state.get("status") == "needs_review" else "validated"


def fan_out_search(state: EstimationState):
    """Conditional edge after classification: one ``Send`` per component.

    With no components it routes straight to ``generate_estimate`` so the graph
    never stalls waiting on an empty fan-out.
    """
    sends = [
        Send("search_component", {"component": component})
        for component in state.get("components") or []
    ]
    return sends or "generate_estimate"


def _recover_then(handler, next_step):
    """Wrap an ``error_handler`` so the graph CONTINUES after the fallback.

    A node whose ``error_handler`` ran does not follow its outgoing edges, so the
    handler must say where to go: ``next_step(state_with_update)`` is the target (or
    the ``Send`` list) the failed node's edge would have chosen.
    """

    async def _handle(state, error: NodeError) -> Command:
        update = await handler(state, error)
        return Command(update=update, goto=next_step({**state, **update}))

    _handle.__name__ = handler.__name__
    return _handle


def build_graph(
    checkpointer=None,
    *,
    search_parallel: bool | None = None,
    hitl: bool | None = None,
):
    """Build and compile the estimation graph.

    ``checkpointer`` persists state per ``thread_id`` (``AsyncPostgresSaver`` in the
    app, ``MemorySaver`` in tests). ``None`` compiles a runnable but non-resumable
    graph (it cannot pause at ``human_review``). ``search_parallel`` / ``hitl``
    override ``GRAPH_SEARCH_PARALLEL`` / ``GRAPH_HITL_ENABLED`` (benchmarks, tests).
    """
    settings = get_settings()
    parallel = settings.GRAPH_SEARCH_PARALLEL if search_parallel is None else search_parallel
    hitl_enabled = settings.GRAPH_HITL_ENABLED if hitl is None else hitl
    retry = retry_policy(settings)
    llm_timeout = node_timeout(settings.GRAPH_NODE_TIMEOUT_S)

    builder = StateGraph(EstimationState)

    builder.add_node(
        "extract_requirements",
        extract_requirements,
        retry_policy=retry,
        timeout=llm_timeout,
        error_handler=_recover_then(
            extract_requirements_fallback, lambda s: "classify_components"
        ),
    )
    builder.add_node(
        "classify_components",
        classify_components,
        retry_policy=retry,
        timeout=llm_timeout,
        error_handler=_recover_then(
            classify_components_fallback,
            fan_out_search if parallel else (lambda s: "search_budgets"),
        ),
    )
    builder.add_node(
        "generate_estimate",
        generate_estimate,
        retry_policy=retry,
        timeout=llm_timeout,
        error_handler=_recover_then(
            generate_estimate_fallback, lambda s: "validate_and_consolidate"
        ),
    )
    builder.add_node("validate_and_consolidate", validate_and_consolidate)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    if parallel:
        builder.add_node(
            "search_component",
            search_component,
            retry_policy=retry,
            timeout=node_timeout(settings.GRAPH_SEARCH_TIMEOUT_S),
            error_handler=_recover_then(
                search_component_fallback, lambda s: "generate_estimate"
            ),
        )
        builder.add_conditional_edges(
            "classify_components",
            fan_out_search,
            ["search_component", "generate_estimate"],
        )
        builder.add_edge("search_component", "generate_estimate")
    else:
        builder.add_node("search_budgets", search_budgets)
        builder.add_edge("classify_components", "search_budgets")
        builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")

    review_target = END
    if hitl_enabled:
        builder.add_node("human_review", human_review)
        builder.add_edge("human_review", END)
        review_target = "human_review"
    builder.add_conditional_edges(
        "validate_and_consolidate",
        route_on_status,
        {"validated": END, "needs_review": review_target},
    )

    return builder.compile(checkpointer=checkpointer)


def run_config(estimation_id: str) -> dict:
    """The graph ``config`` for one run: ``thread_id`` + the fan-out concurrency cap."""
    return {
        "configurable": {"thread_id": estimation_id},
        "max_concurrency": get_settings().GRAPH_SEARCH_MAX_CONCURRENCY,
    }


async def run_graph(graph, *, transcript: str, estimation_id: str) -> dict:
    """Run one estimation and return the terminal (or paused) state.

    ``estimation_id`` is the checkpointer ``thread_id``, so the run is persisted
    under it. The ``estimation graph`` span is the parent of the node spans:
    nested in the HTTP request span when called from the API, and the root of
    the trace when called from a script. A run that pauses at ``human_review``
    returns the state so far (resume it with :func:`resume_graph`).
    """
    with logfire.span(
        "estimation graph {estimation_id}", estimation_id=estimation_id
    ) as span:
        state = await graph.ainvoke(
            {"transcript": transcript, "estimation_id": estimation_id},
            run_config(estimation_id),
        )
        span.set_attribute("status", state.get("status"))
        return state


async def resume_graph(graph, *, estimation_id: str, decision: dict) -> dict:
    """Resume a run paused at ``human_review`` with the human's decision."""
    with logfire.span(
        "estimation graph resume {estimation_id}", estimation_id=estimation_id
    ) as span:
        state = await graph.ainvoke(
            Command(resume=decision), run_config(estimation_id)
        )
        span.set_attribute("status", state.get("status"))
        return state
