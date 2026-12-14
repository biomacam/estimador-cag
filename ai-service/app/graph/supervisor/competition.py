"""Competition pattern: a conservative and an aggressive estimator plus a synthesizer.

The subgraph is a fan-out / fan-in::

              ┌──▶ conservative_estimator ──┐
    START ────┤                             ├──▶ synthesizer ──▶ END
              └──▶ aggressive_estimator ────┘

Both estimators run in the same superstep and never see each other's proposal, so
their divergence is independent signal rather than an echo. They apply different
criteria to the same evidence (risk-first vs reuse-first). ``compute_divergence`` is
pure arithmetic so the uncertainty fed to the human gate is reproducible; the
synthesizer is forbidden from averaging and returns a range plus open questions.
"""

from __future__ import annotations

import asyncio
import operator
from typing import Annotated

import logfire
import structlog
from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from app.config import get_settings
from app.graph.nodes import _max_tokens_for, _reasoning_effort_for
from app.graph.supervisor.schemas import EstimateProposal, SynthesizedEstimate

log = structlog.get_logger()


class CompetitionState(TypedDict, total=False):
    brief: str
    proposals: Annotated[list[dict], operator.add]
    divergence: dict | None
    synthesis: dict | None


_CONSERVATIVE_SYSTEM_PROMPT = (
    "You are a RISK-FIRST senior estimator. You have seen projects blow past their "
    "estimate and you price that memory in. Read the components, their historical "
    "references and consensus anchors, then produce a single total in engineer-days "
    "under these criteria:\n"
    "- Weight INTEGRATION FRICTION heavily: undocumented or legacy interfaces, "
    "third-party SDKs with thin docs, protocols nobody owns anymore.\n"
    "- Treat VAGUE or open scope as LARGER, not smaller — unresolved scope becomes work.\n"
    "- Price CERTIFICATION / COMPLIANCE overhead (audits, security reviews) as real effort.\n"
    "- Count TECHNICAL UNKNOWNS (first-of-its-kind work, components with no historical "
    "analog) as a multiplier, not a footnote.\n"
    "Return your total, the assumptions it rests on, the risks that justify the caution "
    "and one paragraph of reasoning. Set stance to 'conservative'."
)

_AGGRESSIVE_SYSTEM_PROMPT = (
    "You are a REUSE-FIRST senior estimator. You have seen teams gold-plate estimates "
    "out of fear and lose the bid. Read the components, their historical references and "
    "consensus anchors, then produce a single total in engineer-days under these "
    "criteria:\n"
    "- Weight REUSE heavily: strong historical analogs, standard patterns, libraries and "
    "internal components the team already ships.\n"
    "- Treat CLOSED, well-understood scope as containable — do not pad for hypotheticals.\n"
    "- Trust the HISTORICAL REFERENCE HOURS and consensus anchors as the base case.\n"
    "- Assume a COMPETENT team executing familiar work at a normal pace.\n"
    "Return your total, the assumptions it rests on, the risks you are consciously "
    "accepting and one paragraph of reasoning. Set stance to 'aggressive'."
)

_SYNTHESIZER_SYSTEM_PROMPT = (
    "You are the estimation LEAD reconciling two independent estimates of the same "
    "project: a risk-first (conservative) and a reuse-first (aggressive) one. You are "
    "given both proposals and the ARITHMETIC divergence between their totals.\n"
    "\n"
    "DO NOT AVERAGE the two numbers. An average destroys the only useful thing the "
    "disagreement produced. Instead:\n"
    "- Return a RANGE [low, high] that brackets the honest uncertainty. Anchor low near "
    "the reuse-first total and high near the risk-first total; widen it if the "
    "divergence is large.\n"
    "- List the DRIVING ASSUMPTIONS: the few beliefs that most move the number between "
    "low and high.\n"
    "- List the OPEN QUESTIONS whose answers would let a human collapse the range.\n"
    "- Set confidence to reflect the SPREAD: a wide divergence is 'low' confidence in a "
    "single number, however sure each estimator was of their own.\n"
    "Write one paragraph of reasoning that explains the bracket, not an average."
)


def _proposal_lines(proposals: list[dict]) -> str:
    lines: list[str] = []
    for proposal in proposals:
        lines.append(
            f"- [{proposal.get('stance')}] total = "
            f"{proposal.get('total_engineer_days')} engineer-days\n"
            f"    assumptions: {'; '.join(proposal.get('assumptions') or []) or '-'}\n"
            f"    risks: {'; '.join(proposal.get('risks') or []) or '-'}"
        )
    return "\n".join(lines)


def compute_divergence(proposals: list[dict]) -> dict:
    """Return low/high/spread, ``ratio = spread / midpoint`` and a coarse level.

    Pure arithmetic: no model call, so the confidence penalty derived from it is
    reproducible and unit-testable.
    """
    totals = [
        int(proposal["total_engineer_days"])
        for proposal in proposals
        if proposal.get("total_engineer_days") is not None
    ]
    if len(totals) < 2:
        only = totals[0] if totals else 0
        return {"low": only, "high": only, "spread": 0, "ratio": 0.0, "level": "low"}

    low, high = min(totals), max(totals)
    spread = high - low
    midpoint = (low + high) / 2
    ratio = spread / midpoint if midpoint else 0.0
    level = "high" if ratio >= 0.5 else "medium" if ratio >= 0.2 else "low"
    return {
        "low": low,
        "high": high,
        "spread": spread,
        "ratio": round(ratio, 3),
        "level": level,
    }


async def _complete(system_prompt: str, user_message: str, response_model):
    from app.dependencies import get_llm_wrapper

    model = get_settings().GRAPH_GENERATION_MODEL
    result, _meta = await asyncio.to_thread(
        get_llm_wrapper().complete_structured,
        system_prompt=system_prompt,
        user_message=user_message,
        response_model=response_model,
        model_override=model,
        max_tokens=_max_tokens_for(model),
        reasoning_effort=_reasoning_effort_for(model),
    )
    return result


async def _estimate(stance: str, system_prompt: str, brief: str) -> dict:
    proposal = await _complete(system_prompt, brief, EstimateProposal)
    data = proposal.model_dump()
    # Pin the label so both proposals stay distinguishable whatever the model set.
    data["stance"] = stance
    return data


async def conservative_estimator(state: CompetitionState) -> dict:
    with logfire.span("competition: conservative"):
        proposal = await _estimate(
            "conservative", _CONSERVATIVE_SYSTEM_PROMPT, state["brief"]
        )
        log.info("competition_conservative", total=proposal["total_engineer_days"])
        return {"proposals": [proposal]}


async def aggressive_estimator(state: CompetitionState) -> dict:
    with logfire.span("competition: aggressive"):
        proposal = await _estimate(
            "aggressive", _AGGRESSIVE_SYSTEM_PROMPT, state["brief"]
        )
        log.info("competition_aggressive", total=proposal["total_engineer_days"])
        return {"proposals": [proposal]}


async def synthesizer(state: CompetitionState) -> dict:
    """Turn both proposals and their divergence into a range, never an average."""
    with logfire.span("competition: synthesizer"):
        proposals = state.get("proposals") or []
        divergence = compute_divergence(proposals)
        user_message = (
            f"{_proposal_lines(proposals)}\n\n"
            f"Arithmetic divergence: spread = {divergence['spread']} engineer-days "
            f"(low {divergence['low']}, high {divergence['high']}), "
            f"ratio = {divergence['ratio']} ({divergence['level']})."
        )
        synthesis = await _complete(
            _SYNTHESIZER_SYSTEM_PROMPT, user_message, SynthesizedEstimate
        )
        log.info(
            "competition_synthesis",
            low=synthesis.low,
            high=synthesis.high,
            divergence=divergence["ratio"],
        )
        return {"divergence": divergence, "synthesis": synthesis.model_dump()}


def build_competition_subgraph():
    """Compile the subgraph; the two ``START`` edges are the parallel fan-out."""
    builder = StateGraph(CompetitionState)
    builder.add_node("conservative_estimator", conservative_estimator)
    builder.add_node("aggressive_estimator", aggressive_estimator)
    builder.add_node("synthesizer", synthesizer)
    builder.add_edge(START, "conservative_estimator")
    builder.add_edge(START, "aggressive_estimator")
    builder.add_edge("conservative_estimator", "synthesizer")
    builder.add_edge("aggressive_estimator", "synthesizer")
    builder.add_edge("synthesizer", END)
    return builder.compile()


COMPETITION_GRAPH = build_competition_subgraph()
