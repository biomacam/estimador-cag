"""The two-phase hand-written agent: structure first, then hours recovery.

Unlike ``agent_loop.run_estimation_agent`` (one autonomous shot over a raw
transcript), this agent drives the two phases of a reviewed estimation:

* ``run_structure_agent`` — phase 1. A single reasoned ``responses.parse`` that
  decomposes the brief into modules→tasks. NO tools, NO hours.
* ``run_task_hours_recovery_agent`` — phase 2. The reason→act→observe loop, run
  ONLY over the tasks the deterministic per-task pass could not ground: the agent
  reformulates the search, gathers analogs and derives hours with the same
  deterministic consensus.

Same DELIBERATE EXCEPTION as ``agent_loop``: it talks to the raw OpenAI Responses
API instead of ``LLMWrapper`` so every step is visible in the trace. Phase 2 uses
stateful chaining (``previous_response_id`` + only the new
``function_call_output`` items) until a turn has no tool calls or
``max_iterations`` trips. Recovered hours come from the ``derive_task_hours``
outputs — there is no terminal ``responses.parse``.
"""

from __future__ import annotations

import json
from typing import Any

import structlog

from app.agentic.agent_loop import _extract_reasoning_summary, _function_calls
from app.agentic.agent_schemas import (
    AgentStep,
    AgentStructure,
    AgentTaskDerivation,
    AgentTaskHoursRun,
    AgentTaskRef,
    AgentTrace,
)
from app.agentic.two_phase_tools import (
    HOURS_TOOL_SCHEMAS,
    ConsensusFn,
    TaskRetrievalBackend,
    dispatch_hours_tool,
)
from app.services.reasoning import reasoning_params

log = structlog.get_logger()

STRUCTURE_SYSTEM_PROMPT = """\
You are a senior software-delivery architect acting as an estimation agent. You \
receive a structured project brief and must DECOMPOSE it into the functional \
MODULES and the concrete engineering TASKS needed to deliver it.

This is a STRUCTURE-ONLY step: you do NOT estimate hours and you have NO \
historical sources — rely on your engineering judgement about what the project \
entails. The hours are derived in a later step by searching a historical corpus \
per task, so a good, granular decomposition here is what matters.

- Organise the work into functional blocks (e.g. Authentication & Access, \
Payments & Billing, Core Domain, Data & Integrations, Frontend/UX, Infrastructure \
& DevOps, Security & Compliance, QA & Testing, Project Management). Use the \
modules that fit THIS project; add sector-specific ones when the brief calls for \
them; omit the ones that do not apply.
- Within each module, break the work into granular tasks with a short \
`description`. Be thorough — typically 5-9 modules with several tasks each — so a \
delivery team could plan from it.
- Set `confidence` from how well-specified the brief is, and explain your \
decomposition in `reasoning`. If the brief is too vague to scope responsibly, \
return an empty `modules` list and say so in `reasoning`.\
"""

HOURS_RECOVERY_SYSTEM_PROMPT = """\
You are an estimation agent recovering hours for tasks that the standard per-task \
search could NOT ground. Each task below came back with no usable historical \
analog (or a low-confidence / contradictory one). Your job is to try harder.

Method — for EACH task in the list:
1. Call `search_budgets` with a focused, task-specific query. If the first search \
finds nothing usable, REFORMULATE — reword it, use synonyms, describe the \
underlying capability instead of the product name, or relax/drop the sector \
filter — and search again. You decide how many attempts a task is worth.
2. When you have historical analogs, call `derive_task_hours` with the task and \
those neighbours (pass each neighbour's estimated_hours AND its distance exactly \
as search_budgets returned them). This computes the hours deterministically.
3. If after genuine effort you still find no analog, leave that task unresolved — \
do NOT invent hours. Move on to the next task.

When you have processed every task, call `validate_estimate` once over the tasks \
you managed to ground, address anything it flags, then stop calling tools.

You have exactly these tools: `search_budgets`, `derive_task_hours`, \
`validate_estimate`. Never invent hours: they must come from `derive_task_hours`.\
"""


def _with_persona(base: str, persona: str | None) -> str:
    if persona and persona.strip():
        return f"{base}\n\n# Additional operator instructions\n{persona.strip()}"
    return base


async def run_structure_agent(
    brief: str,
    *,
    client: Any,
    model: str,
    reasoning_effort: str = "medium",
    persona: str | None = None,
) -> tuple[AgentStructure, AgentTrace]:
    """Phase 1 — propose the module→task structure (no tools, no hours).

    Returns the structure plus a one-step trace carrying the reasoning summary.
    """
    log.info(
        "agent_structure_start",
        model=model,
        effort=reasoning_effort,
        persona=bool(persona),
    )
    response = await client.responses.parse(
        model=model,
        instructions=_with_persona(STRUCTURE_SYSTEM_PROMPT, persona),
        input=[{"role": "user", "content": brief}],
        **reasoning_params(model, reasoning_effort),
        text_format=AgentStructure,
        store=True,
    )
    structure: AgentStructure = response.output_parsed
    reasoning_summary = _extract_reasoning_summary(
        getattr(response, "output", []) or []
    )

    task_count = sum(len(m.tasks) for m in structure.modules)
    trace = AgentTrace(
        steps=[
            AgentStep(
                step=1,
                reasoning_summary=reasoning_summary,
                tool="propose_structure",
                tool_args={"modules": len(structure.modules), "tasks": task_count},
                observation=(
                    f"decomposed into {len(structure.modules)} modules / {task_count} tasks "
                    f"(confidence={structure.confidence})"
                ),
            )
        ]
    )
    log.info(
        "agent_structure_done",
        modules=len(structure.modules),
        tasks=task_count,
        confidence=structure.confidence,
    )
    return structure, trace


async def run_task_hours_recovery_agent(
    flagged_tasks: list[AgentTaskRef],
    *,
    client: Any,
    model: str,
    reasoning_effort: str = "medium",
    max_iterations: int = 10,
    retrieval_backend: TaskRetrievalBackend,
    consensus_fn: ConsensusFn,
    persona: str | None = None,
) -> AgentTaskHoursRun:
    """Phase 2 — the reason→act→observe loop over the flagged tasks only."""
    if not flagged_tasks:
        return AgentTaskHoursRun(derivations=[], trace=AgentTrace(), iterations=0)

    task_lines = "\n".join(
        f"- module={t.module!r} task={t.task!r}"
        + (f" description={t.description!r}" if t.description else "")
        + f" (flagged: {t.reason})"
        for t in flagged_tasks
    )
    user_message = (
        "Recover hours for these tasks. For each, search historical analogs "
        "(reformulating as needed) and derive its hours; leave it unresolved if no "
        f"analog exists.\n\n{task_lines}"
    )

    trace = AgentTrace()
    derivations: dict[tuple[str, str], AgentTaskDerivation] = {}
    step_no = 0
    stopped_reason = "completed"

    log.info(
        "agent_hours_recovery_start",
        model=model,
        effort=reasoning_effort,
        flagged=len(flagged_tasks),
        persona=bool(persona),
    )
    response = await client.responses.create(
        model=model,
        instructions=_with_persona(HOURS_RECOVERY_SYSTEM_PROMPT, persona),
        input=[{"role": "user", "content": user_message}],
        tools=HOURS_TOOL_SCHEMAS,
        **reasoning_params(model, reasoning_effort),
        store=True,
    )
    iterations = 1

    while True:
        calls = _function_calls(response.output)
        if not calls:
            break
        if iterations >= max_iterations:
            stopped_reason = "max_iterations"
            log.warning("agent_max_iterations_reached", iterations=iterations)
            break

        # gpt-5 reasons once per turn even with parallel tool calls: attach the
        # summary to the turn's first step and point the siblings at it.
        reasoning_summary = _extract_reasoning_summary(response.output)
        first_step_in_turn = step_no + 1
        tool_outputs: list[dict[str, Any]] = []
        for call in calls:
            step_no += 1
            step_reasoning = (
                reasoning_summary
                if step_no == first_step_in_turn
                else f"(parallel tool call in the same turn as STEP {first_step_in_turn})"
            )
            name = getattr(call, "name", "unknown")
            try:
                raw_args = json.loads(call.arguments)
            except (json.JSONDecodeError, TypeError) as exc:
                raw_args = {}
                result: dict[str, Any] = {
                    "error": f"arguments were not valid JSON: {exc}"
                }
            else:
                try:
                    result = await dispatch_hours_tool(
                        name,
                        raw_args,
                        backend=retrieval_backend,
                        consensus_fn=consensus_fn,
                    )
                except Exception as exc:  # noqa: BLE001 — return the error so the model self-corrects.
                    log.warning("agent_tool_error", tool=name, error=str(exc)[:200])
                    result = {"error": f"{type(exc).__name__}: {exc}"}

            if name == "derive_task_hours" and "error" not in result:
                key = (str(result.get("module", "")), str(result.get("task", "")))
                derivations[key] = AgentTaskDerivation(
                    module=key[0],
                    task=key[1],
                    estimated_hours=result.get("estimated_hours"),
                    reliability=result.get("reliability"),
                    has_match=bool(result.get("has_match", False)),
                )

            observation = (
                result.get("summary") or result.get("error") or json.dumps(result)[:200]
            )
            trace.steps.append(
                AgentStep(
                    step=step_no,
                    reasoning_summary=step_reasoning,
                    tool=name,
                    tool_args=raw_args,
                    observation=observation,
                )
            )
            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(result),
                }
            )

        response = await client.responses.create(
            model=model,
            previous_response_id=response.id,
            input=tool_outputs,
            tools=HOURS_TOOL_SCHEMAS,
            **reasoning_params(model, reasoning_effort),
            store=True,
        )
        iterations += 1

    log.info(
        "agent_hours_recovery_done",
        iterations=iterations,
        steps=len(trace.steps),
        derived=len(derivations),
        stopped_reason=stopped_reason,
    )
    return AgentTaskHoursRun(
        derivations=list(derivations.values()),
        trace=trace,
        iterations=iterations,
        stopped_reason=stopped_reason,
    )
