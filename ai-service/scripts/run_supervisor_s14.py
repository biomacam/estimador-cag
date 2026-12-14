#!/usr/bin/env python3
"""Run the Session 14 supervisor graph and print routing, audit and review state."""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import sys
from contextlib import nullcontext
from pathlib import Path

import logfire
from langgraph.types import Command

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import get_settings
from app.graph.supervisor.build import build_supervisor_graph
from app.graph.supervisor.privilege import guarded_dispatch
from app.graph.supervisor.sandbox import (
    AGENT_TOOL_GRANTS,
    SAVE_ESTIMATE_TOOL,
    TOOL_RISK,
    ActionRequest,
    execute_guarded,
)
from app.graph.supervisor.schemas import (
    EstimateProposal,
    SupervisorDecision,
    SynthesizedEstimate,
)

DEFAULT_TRANSCRIPT = (
    REPO_ROOT / "exercises" / "session-14" / "sample_transcript_edge_case.txt"
)
STUB_PATH = REPO_ROOT / "exercises" / "session-12" / "reference_retrieval.py"


def _install_stub_backend() -> None:
    spec = importlib.util.spec_from_file_location("reference_retrieval", STUB_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load retrieval stub from {STUB_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    async def stub_backend(query: str, sectors: list[str] | None) -> list[dict]:
        filters = {"sectors": sectors} if sectors else None
        return module.search_budgets_stub(query, filters)

    from app.graph.supervisor import agents

    agents.make_retrieval_backend = lambda *_args, **_kwargs: stub_backend


def _install_demo_mode() -> None:
    """Replace the model and telemetry with deterministic local-only doubles."""
    from app import dependencies
    from app.graph.schemas import (
        ComponentClassification,
        ComponentEstimate,
        ComponentModel,
        ConsolidatedEstimate,
        RequirementsExtraction,
    )

    class DemoWrapper:
        def __init__(self) -> None:
            self.routes = iter(
                [
                    "requirements_extractor",
                    "budget_searcher",
                    "estimate_generator",
                    "coherence_validator",
                    "finish",
                ]
            )

        def complete_structured(self, *, response_model, system_prompt="", **_kwargs):
            if response_model is EstimateProposal:
                if "RISK-FIRST" in system_prompt:
                    return EstimateProposal(
                        stance="conservative",
                        total_engineer_days=210,
                        assumptions=["Quantum key exchange has no internal precedent"],
                        risks=["Undocumented third-party protocol", "Security audit"],
                        reasoning="Scripted risk-first proposal.",
                    ), {}
                return EstimateProposal(
                    stance="aggressive",
                    total_engineer_days=130,
                    assumptions=["Backend API reuses the historical analog"],
                    risks=["Quantum integration may need a spike"],
                    reasoning="Scripted reuse-first proposal.",
                ), {}
            if response_model is SynthesizedEstimate:
                return SynthesizedEstimate(
                    low=130,
                    high=220,
                    driving_assumptions=["Maturity of the quantum key exchange SDK"],
                    open_questions=[
                        "Is there a sandbox and documentation for the key exchange?",
                        "Is a formal security audit in scope?",
                    ],
                    confidence="low",
                    reasoning="Scripted bracket between both stances.",
                ), {}
            if response_model is SupervisorDecision:
                target = next(self.routes)
                return SupervisorDecision(
                    next_agent=target,
                    reason=f"demo router selects {target}",
                    confidence=0.9,
                ), {}
            if response_model is RequirementsExtraction:
                return RequirementsExtraction(
                    requirements=[
                        "Build a logistics API",
                        "Integrate an untested quantum key exchange service",
                    ]
                ), {}
            if response_model is ComponentClassification:
                return ComponentClassification(
                    components=[
                        ComponentModel(name="Backend API", category="backend"),
                        ComponentModel(
                            name="Quantum key exchange", category="specialized"
                        ),
                    ]
                ), {}
            if response_model is ConsolidatedEstimate:
                return ConsolidatedEstimate(
                    components=[
                        ComponentEstimate(
                            name="Backend API",
                            engineer_days=120,
                            rationale="Illustrative consensus anchor.",
                        ),
                        ComponentEstimate(
                            name="Quantum key exchange",
                            engineer_days=None,
                            rationale="No historical analog in the demo corpus.",
                        ),
                    ],
                    total_engineer_days=120,
                    confidence="low",
                    reasoning="Scripted local demonstration.",
                ), {}
            raise ValueError(f"Unexpected structured response: {response_model}")

    wrapper = DemoWrapper()
    dependencies.get_llm_wrapper = lambda: wrapper
    logfire.span = lambda *_args, **_kwargs: nullcontext()


def _install_violation_probe() -> None:
    """Demonstrate a denied tool call without putting one in production agents."""
    from app.graph.supervisor import agents, build

    original = agents.budget_searcher

    async def probing_budget_searcher(state):
        _result, denial = await guarded_dispatch(
            "budget_searcher",
            "validate_estimate",
            {"components": [], "total_hours": 0},
            step=int(state.get("supervisor_steps") or 0),
            estimation_id=state.get("estimation_id"),
        )
        update = await original(state)
        return {
            **update,
            "agent_contributions": [
                denial,
                *(update.get("agent_contributions") or []),
            ],
        }

    agents.budget_searcher = probing_budget_searcher
    build.AGENT_NODES["budget_searcher"] = probing_budget_searcher

    original_persistence = agents.persistence_agent

    async def probing_persistence_agent(state):
        """Attempt a cross-run write first: tenancy must deny it before the real save."""
        _result, denial = await execute_guarded(
            ActionRequest(
                agent="persistence_agent",
                tool=SAVE_ESTIMATE_TOOL,
                args={
                    "estimation_id": "another-run",
                    "estimate": state.get("estimate") or {},
                },
                estimation_id=state.get("estimation_id"),
                step=int(state.get("supervisor_steps") or 0),
            ),
            state,
        )
        update = await original_persistence(state)
        return {
            **update,
            "agent_contributions": [
                denial,
                *(update.get("agent_contributions") or []),
            ],
        }

    build.persistence_agent = probing_persistence_agent


def _render(state: dict, decision: str | None, *, demo: bool) -> str:
    lines = [
        "=" * 78,
        "SESSION 14 - SUPERVISOR MULTI-AGENT RUN",
        "DEMO (scripted model and local retrieval)" if demo else "",
        "=" * 78,
        "",
        "ROUTING",
    ]
    for row in state.get("routing_history") or []:
        lines.append(
            f"  {row['step'] + 1}. supervisor -> {row['next_agent']} "
            f"[{row.get('source')}] {row.get('reason')}"
        )

    lines.extend(["", "TOOL PRIVILEGE"])
    for agent, tools in AGENT_TOOL_GRANTS.items():
        granted = ", ".join(f"{tool} ({TOOL_RISK[tool]})" for tool in sorted(tools))
        lines.append(f"  {agent}: {granted or '(no tools)'}")

    lines.extend(["", "AUDIT TRAIL"])
    for row in state.get("agent_contributions") or []:
        lines.append(
            f"  [{row.get('outcome')}] {row.get('agent')} / {row.get('action')} "
            f"tool={row.get('tool') or '-'} digest={row.get('args_digest') or '-'}: "
            f"{row.get('summary', '')}"
        )

    lines.extend(["", "HUMAN REVIEW"])
    reasons = state.get("review_reasons") or []
    lines.append(f"  triggered: {'yes' if state.get('needs_human_review') else 'no'}")
    lines.extend(f"  - {reason}" for reason in reasons)
    lines.append(f"  decision: {decision or 'not required'}")

    estimate = state.get("estimate") or {}
    lines.extend(["", "ESTIMATE"])
    for component in estimate.get("components") or []:
        days = component.get("engineer_days")
        lines.append(
            f"  {component.get('name')}: "
            f"{f'{days}d' if days is not None else 'unbudgeted'}"
        )
    lines.append(
        f"  total: {estimate.get('total_engineer_days')}d; "
        f"status: {state.get('status')}; "
        f"confidence: {state.get('confidence'):.2f}"
        if state.get("confidence") is not None
        else f"  total: {estimate.get('total_engineer_days')}d; "
        f"status: {state.get('status')}; confidence: n/a"
    )
    lines.extend(f"  issue: {issue}" for issue in state.get("errors") or [])

    if state.get("persist_requested"):
        saved = state.get("saved") or {}
        status = "yes" if saved.get("ok") else "no"
        detail = saved.get("error") or saved.get("summary") or "not attempted"
        lines.extend(["", "PERSISTENCE (sandboxed)", f"  saved: {status} ({detail})"])
    if state.get("proposals"):
        lines.extend(["", "COMPETITION"])
        for proposal in state["proposals"]:
            lines.append(
                f"  [{proposal.get('stance')}] {proposal.get('total_engineer_days')}d"
            )
            lines.extend(
                f"    assumption: {item}" for item in proposal.get("assumptions") or []
            )
            lines.extend(f"    risk: {item}" for item in proposal.get("risks") or [])
        divergence = state.get("divergence") or {}
        lines.append(
            f"  divergence: spread {divergence.get('spread')}d, "
            f"ratio {divergence.get('ratio')} ({divergence.get('level')})"
        )
        synthesis = state.get("synthesis") or {}
        lines.append(
            f"  synthesis: range {synthesis.get('low')}..{synthesis.get('high')}d "
            f"(confidence {synthesis.get('confidence')})"
        )
        lines.extend(
            f"    driving assumption: {item}"
            for item in synthesis.get("driving_assumptions") or []
        )
        lines.extend(
            f"    open question: {item}"
            for item in synthesis.get("open_questions") or []
        )
    return "\n".join(lines) + "\n"


async def _run(graph, transcript: str, estimation_id: str, decision: str):
    config = {"configurable": {"thread_id": f"s14:{estimation_id}"}}
    await graph.ainvoke(
        {"transcript": transcript, "estimation_id": estimation_id}, config
    )
    answered = None
    while True:
        snapshot = await graph.aget_state(config)
        if not snapshot.next:
            return snapshot.values, answered
        interrupts = getattr(snapshot, "interrupts", None) or ()
        if not interrupts:
            await graph.ainvoke(None, config)
            continue
        answered = decision
        await graph.ainvoke(
            Command(
                resume={
                    "decision": decision,
                    "note": "auto-decided by the Session 14 runner",
                }
            ),
            config,
        )


async def _run_async(args: argparse.Namespace) -> int:
    settings = get_settings()
    if not args.demo and not settings.is_llm_configured:
        print("Configure OPENAI_API_KEY or ANTHROPIC_API_KEY first.", file=sys.stderr)
        return 1
    transcript_path = Path(args.transcript)
    if not transcript_path.exists():
        print(f"Transcript not found: {transcript_path}", file=sys.stderr)
        return 1

    if args.demo:
        args.memory = True
        _install_demo_mode()
    else:
        from app.graph.observability import configure_logfire

        configure_logfire()
    if args.stub or args.demo:
        _install_stub_backend()
    if args.violate:
        _install_violation_probe()

    estimation_id = args.estimation_id or f"s14-{transcript_path.stem}"
    competitive = args.compete or settings.SUPERVISOR_COMPETITION_ENABLED
    sandboxed = args.sandbox or settings.SUPERVISOR_PERSISTENCE_ENABLED
    if args.memory:
        from langgraph.checkpoint.memory import MemorySaver

        graph = build_supervisor_graph(
            MemorySaver(), competitive=competitive, sandboxed=sandboxed
        )
        state, answered = await _run(
            graph, transcript_path.read_text(encoding="utf-8"), estimation_id, args.decision
        )
    else:
        from app.graph.checkpointer import open_checkpointer

        async with open_checkpointer() as checkpointer:
            graph = build_supervisor_graph(
                checkpointer, competitive=competitive, sandboxed=sandboxed
            )
            state, answered = await _run(
                graph,
                transcript_path.read_text(encoding="utf-8"),
                estimation_id,
                args.decision,
            )

    rendered = _render(state, answered, demo=args.demo)
    print(rendered)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
        print(f"Wrote {out_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transcript", default=str(DEFAULT_TRANSCRIPT))
    parser.add_argument("--estimation-id")
    parser.add_argument(
        "--decision",
        choices=["approve", "adjust", "reject"],
        default="approve",
    )
    parser.add_argument("--memory", action="store_true")
    parser.add_argument("--stub", action="store_true")
    parser.add_argument("--violate", action="store_true")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument(
        "--compete",
        action="store_true",
        help="Run the estimate step as a conservative-vs-aggressive competition.",
    )
    parser.add_argument(
        "--sandbox",
        action="store_true",
        help="Queue a guarded, human-authorised save_estimate after the review gate.",
    )
    parser.add_argument("--out")
    return asyncio.run(_run_async(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
