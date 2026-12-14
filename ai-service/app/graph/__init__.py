"""The estimation flow as an explicit LangGraph ``StateGraph``.

Where ``app.agentic`` drives the flow with a hand-written reason→act→observe loop,
this package expresses it as a graph: five typed nodes wired sequentially, a shared
``TypedDict`` state with accumulator reducers, a Postgres checkpointer for
persistence and Logfire spans for observability::

    START → extract_requirements → classify_components → search_budgets
          → generate_estimate → validate_and_consolidate → END

The graph is orchestration (it composes ``app.rag`` retrieval with ``LLMWrapper``
generation), like ``app.services``. Nodes self-wire their dependencies through
local ``from app.dependencies import ...`` imports so each node stays a pure
``state -> partial update`` function that tests can drive with fakes.

The external contract (``app.schemas.graph_estimation``) is unchanged in spirit:
transcript in, structured estimate + ``status`` out.
"""

from __future__ import annotations

from app.graph.build import build_graph, run_graph
from app.graph.state import BudgetMatch, Component, EstimationState

__all__ = ["BudgetMatch", "Component", "EstimationState", "build_graph", "run_graph"]
