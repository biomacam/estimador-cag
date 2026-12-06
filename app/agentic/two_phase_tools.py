"""Tools of the two-phase agent: flat Responses schemas + Python implementations.

Phase 1 (structure) uses NO tools. Phase 2 (hours recovery) uses three:

* ``search_budgets`` — searches the historical TASK corpus through an injected
  ``(query, sectors)`` backend (``app.rag.agent_retrieval.make_retrieval_backend``
  in production, a stub in tests). It does not reimplement retrieval.
* ``derive_task_hours`` — deterministic, non-LLM: runs the SAME distance-weighted
  consensus as the per-task path (injected ``consensus_fn``) over the analogs the
  agent gathered. The agent decides the search; the arithmetic stays deterministic.
* ``validate_estimate`` — guardrails over the recovered hours (shared with the
  single-shot agent in ``agent_tools``).

Both injected dependencies are STRUCTURAL callable types, so this module does not
depend on the RAG implementations. Every schema is ``strict: true`` (all
properties ``required``, optionality via nullable unions, and
``additionalProperties: false`` at every object level).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

import structlog

from app.agentic.agent_schemas import DeriveTaskHoursArgs, SearchBudgetsArgs
from app.agentic.agent_tools import validate_estimate

log = structlog.get_logger()

# ``(query, sectors) -> list[dict]`` — the conductor injects the RAG backend.
TaskRetrievalBackend = Callable[
    [str, list[str] | None], Awaitable[list[dict[str, Any]]]
]

# ``[(hours, distance), ...] -> (hours, reliability, dispersion)`` — the conductor
# injects ``app.rag.task_hours.distance_weighted_consensus``.
ConsensusFn = Callable[[list[tuple[int, float]]], tuple[int, float, float]]


SEARCH_BUDGETS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "search_budgets",
    "description": (
        "Search historical project tasks for work analogous to ONE task you are "
        "trying to cost, and return the matching items with their recorded effort "
        "in engineer-hours. Call this once per task you need to ground. Use a "
        "focused, task-specific query — reformulate it (different wording, "
        "synonyms, or drop/relax a filter) if the first search finds nothing. "
        "Returns a list of historical items, each with an id, a text preview, its "
        "sector, its recorded engineer-hours and its distance; pass those "
        "(hours + distance) as the neighbors for derive_task_hours."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Natural-language description of the single task to find "
                    "analogs for, e.g. 'OAuth2 authentication backend with JWT and "
                    "multi-tenant token isolation'."
                ),
            },
            "filters": {
                "type": ["object", "null"],
                "description": "Optional structural filters. Pass null to search across everything.",
                "properties": {
                    "sectors": {
                        "type": ["array", "null"],
                        "items": {"type": "string"},
                        "description": "Restrict to these client sectors, e.g. ['finance'].",
                    },
                    "component_type": {
                        "type": ["string", "null"],
                        "description": "Free-text hint about the kind of component, e.g. 'mobile app'.",
                    },
                },
                "required": ["sectors", "component_type"],
                "additionalProperties": False,
            },
        },
        "required": ["query", "filters"],
        "additionalProperties": False,
    },
    "strict": True,
}

DERIVE_TASK_HOURS_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "derive_task_hours",
    "description": (
        "Deterministically derive the engineer-hours for ONE task from the "
        "historical analogs you found with search_budgets. It computes a "
        "distance-weighted consensus of the neighbours' hours (closer analogs "
        "count more) plus a 0..1 reliability score — the SAME arithmetic the "
        "standard pipeline uses. Pass the neighbours exactly as search_budgets "
        "returned them (each with its estimated_hours AND its distance). Call this "
        "once you have gathered analogs for the task. This does NOT call a model — "
        "it is pure arithmetic, so its output is reproducible. If you found no "
        "usable analog, do NOT call this with an empty list; report the task as "
        "unresolved instead."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "module": {"type": "string", "description": "Module the task belongs to."},
            "task": {"type": "string", "description": "Task name (echoed back)."},
            "neighbors": {
                "type": "array",
                "description": "Historical analogs from search_budgets that anchor this task.",
                "items": {
                    "type": "object",
                    "properties": {
                        "estimated_hours": {
                            "type": "integer",
                            "description": "Recorded engineer-hours for the analog.",
                        },
                        "distance": {
                            "type": "number",
                            "description": "Cosine distance from search_budgets (lower = closer).",
                        },
                        "source_id": {
                            "type": ["integer", "null"],
                            "description": "DB id of the analog chunk (the search result 'id').",
                        },
                        "budget_id": {
                            "type": ["string", "null"],
                            "description": "Traceable parent budget id, if any.",
                        },
                    },
                    "required": [
                        "estimated_hours",
                        "distance",
                        "source_id",
                        "budget_id",
                    ],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["module", "task", "neighbors"],
        "additionalProperties": False,
    },
    "strict": True,
}

VALIDATE_ESTIMATE_TOOL: dict[str, Any] = {
    "type": "function",
    "name": "validate_estimate",
    "description": (
        "Run sanity-check guardrails over the hours you recovered before finishing. "
        "It flags tasks with no historical reference, tasks whose hours are far "
        "outside the range of their references, a total that does not match the sum "
        "of the tasks, and non-positive or implausibly large totals. Call this as "
        "the LAST step, once you have derived hours for the tasks you could ground, "
        "and address any issues it reports. Returns {ok, issues}."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "components": {
                "type": "array",
                "description": "The recovered tasks, with their final hours and references.",
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "estimated_hours": {"type": "number"},
                        "reference_amounts": {
                            "type": "array",
                            "items": {"type": "number"},
                        },
                    },
                    "required": ["name", "estimated_hours", "reference_amounts"],
                    "additionalProperties": False,
                },
            },
            "total_hours": {
                "type": "number",
                "description": "The sum of the recovered task hours.",
            },
        },
        "required": ["components", "total_hours"],
        "additionalProperties": False,
    },
    "strict": True,
}

HOURS_TOOL_SCHEMAS: list[dict[str, Any]] = [
    SEARCH_BUDGETS_TOOL,
    DERIVE_TASK_HOURS_TOOL,
    VALIDATE_ESTIMATE_TOOL,
]


async def search_budgets(
    raw_args: dict[str, Any], *, backend: TaskRetrievalBackend
) -> dict[str, Any]:
    """Retrieve historical task analogs for one task via the injected backend."""
    args = SearchBudgetsArgs.model_validate(raw_args)
    sectors = args.filters.sectors if args.filters else None
    items = await backend(args.query, sectors)
    hours = [
        it["estimated_hours"] for it in items if it.get("estimated_hours") is not None
    ]
    summary = (
        f"{len(items)} historical items for {args.query!r}; hours={hours}"
        if items
        else f"no historical items for {args.query!r}"
    )
    log.info("agent_tool_search_budgets", query=args.query, results=len(items))
    return {"items": items, "count": len(items), "summary": summary}


def derive_task_hours(
    raw_args: dict[str, Any], *, consensus_fn: ConsensusFn
) -> dict[str, Any]:
    """Distance-weighted consensus over the analogs the agent found. No LLM."""
    args = DeriveTaskHoursArgs.model_validate(raw_args)
    if not args.neighbors:
        # An empty consensus is meaningless: report no-match instead of a fabricated zero.
        return {
            "module": args.module,
            "task": args.task,
            "has_match": False,
            "summary": f"no neighbours supplied for {args.task!r}; task left unresolved",
        }
    pairs = [(n.estimated_hours, n.distance) for n in args.neighbors]
    hours, reliability, dispersion = consensus_fn(pairs)
    log.info(
        "agent_tool_derive_task_hours",
        task=args.task,
        neighbors=len(pairs),
        hours=hours,
        reliability=reliability,
    )
    return {
        "module": args.module,
        "task": args.task,
        "estimated_hours": hours,
        "reliability": reliability,
        "dispersion": dispersion,
        "has_match": True,
        "summary": f"{args.task!r}: {hours}h (reliability {reliability}) from {len(pairs)} analogs",
    }


async def dispatch_hours_tool(
    name: str,
    raw_args: dict[str, Any],
    *,
    backend: TaskRetrievalBackend,
    consensus_fn: ConsensusFn,
) -> dict[str, Any]:
    """Route a phase-2 tool call to its implementation.

    Raises for an unknown tool; the loop maps any exception (including
    ``pydantic.ValidationError``) to an error string returned to the model.
    """
    if name == "search_budgets":
        return await search_budgets(raw_args, backend=backend)
    if name == "derive_task_hours":
        return derive_task_hours(raw_args, consensus_fn=consensus_fn)
    if name == "validate_estimate":
        return validate_estimate(raw_args)
    raise ValueError(f"Unknown tool: {name!r}")
