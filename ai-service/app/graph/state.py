"""The graph's shared, typed state.

A LangGraph ``StateGraph`` threads ONE state object through every node; each node
returns a *partial* update that LangGraph merges in. Most fields are
last-writer-wins. A field annotated with a **reducer** delegates the merge to it, so
a node returns only the *new* items and LangGraph combines them with what earlier
nodes (or parallel branches) accumulated:

* ``budget_matches`` — each search branch returns its component's matches; the keyed
  ``merge_budget_matches`` reducer combines the parallel branches and replaces (not
  duplicates) a component's matches when a branch is retried or re-entered.
* ``errors`` — ``operator.add``: any node can append a soft failure without
  clobbering earlier ones.
* ``review_decision`` — the human reviewer's resume payload, kept for audit.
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


def merge_budget_matches(
    existing: list[BudgetMatch] | None, new: list[BudgetMatch] | None
) -> list[BudgetMatch]:
    """Reducer for ``budget_matches``: REPLACES a component's matches, never appends twice.

    Each search branch owns one component. If a branch is retried (or a resume
    re-enters the fan-out) its fresh matches replace the earlier ones instead of
    duplicating them, which ``operator.add`` would. Concurrent branches of different
    components simply concatenate, in arrival order.
    """
    replaced = {m["component"] for m in new or []}
    kept = [m for m in existing or [] if m["component"] not in replaced]
    return kept + list(new or [])


class EstimationState(TypedDict, total=False):
    """The state threaded through the graph.

    ``total=False`` so a node may return a partial dict; the initial invoke only
    supplies ``transcript`` and ``estimation_id``.
    """

    transcript: str
    estimation_id: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], merge_budget_matches]
    estimate: dict | None
    status: str | None  # "validated" | "needs_review"
    errors: Annotated[list[str], operator.add]
    # Human-in-the-loop resume payload (audit); set only when `human_review` ran.
    review_decision: dict | None
