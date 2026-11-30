"""The graph's shared, typed state.

A LangGraph ``StateGraph`` threads ONE state object through every node; each node
returns a *partial* update that LangGraph merges in. Most fields are
last-writer-wins. A field annotated with a **reducer** delegates the merge to it —
here ``operator.add``, so a node returns only the *new* items and LangGraph appends
them to what earlier nodes accumulated:

* ``budget_matches`` — ``search_budgets`` returns each component's matches; the
  reducer grows the list (and would merge concurrent branches if the search is
  later parallelised).
* ``errors`` — any node can append a soft failure without clobbering earlier ones.
"""

from __future__ import annotations

import operator
from typing import Annotated

# Pydantic (the response model embeds Component/BudgetMatch) requires the
# typing_extensions TypedDict; LangGraph accepts it too.
from typing_extensions import TypedDict


class Component(TypedDict):
    """One functional component the project decomposes into."""

    name: str
    category: str


class BudgetMatch(TypedDict):
    """A historical reference retrieved for a component.

    ``amount`` is the matched historical task's recorded engineer-HOURS (the
    grounding number); ``distance`` is its cosine distance (lower = closer).
    """

    component: str
    reference_budget_id: str | None
    amount: float
    distance: float


class EstimationState(TypedDict, total=False):
    """The state threaded through the graph.

    ``total=False`` so a node may return a partial dict; the initial invoke only
    supplies ``transcript`` and ``estimation_id``.
    """

    transcript: str
    estimation_id: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict | None
    status: str | None  # "validated" | "needs_review"
    errors: Annotated[list[str], operator.add]
