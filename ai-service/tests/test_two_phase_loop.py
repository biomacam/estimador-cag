"""Unit tests for the two-phase agent loop, driven by a fake AsyncOpenAI client.

No network: a scripted fake returns canned Responses API outputs so we can assert
phase-1 structure parsing and phase-2 recovery (search→derive, call_id echoing,
the max-iterations safeguard, derivation capture and error handling).
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from app.agentic.agent_schemas import (
    AgentModuleNode,
    AgentStructure,
    AgentTaskNode,
    AgentTaskRef,
)
from app.agentic.two_phase_loop import (
    run_structure_agent,
    run_task_hours_recovery_agent,
)
from app.rag.task_hours import distance_weighted_consensus


def _function_call(name: str, call_id: str, arguments: dict):
    return SimpleNamespace(
        type="function_call",
        name=name,
        call_id=call_id,
        arguments=json.dumps(arguments),
    )


def _reasoning(text: str):
    return SimpleNamespace(type="reasoning", summary=[SimpleNamespace(text=text)])


def _message():
    return SimpleNamespace(type="message", role="assistant", content=[])


class _FakeResponses:
    def __init__(self, scripted_outputs: list[list] | None = None, parsed=None):
        self._scripted = scripted_outputs or []
        self._parsed = parsed
        self._i = 0
        self.create_calls: list[dict] = []
        self.parse_calls: list[dict] = []

    async def create(self, **kwargs):
        self.create_calls.append(kwargs)
        output = self._scripted[min(self._i, len(self._scripted) - 1)]
        self._i += 1
        return SimpleNamespace(output=output, id=f"resp_{self._i}")

    async def parse(self, **kwargs):
        self.parse_calls.append(kwargs)
        return SimpleNamespace(
            output_parsed=self._parsed,
            output=[_reasoning("Split the project into auth and reporting.")],
        )


class _FakeClient:
    def __init__(self, responses: _FakeResponses):
        self.responses = responses


async def _stub_backend(query: str, sectors: list[str] | None) -> list[dict]:
    return [
        {"id": 1, "estimated_hours": 100, "content_preview": "x", "distance": 0.1},
        {"id": 2, "estimated_hours": 140, "content_preview": "y", "distance": 0.3},
    ]


def _run_recovery(script, flagged=None, model="gpt-5-mini", **kwargs):
    fake = _FakeResponses(script)
    run = asyncio.run(
        run_task_hours_recovery_agent(
            _flagged() if flagged is None else flagged,
            client=_FakeClient(fake),
            model=model,
            retrieval_backend=_stub_backend,
            consensus_fn=distance_weighted_consensus,
            **kwargs,
        )
    )
    return run, fake


def _flagged():
    return [
        AgentTaskRef(module="Auth", task="OAuth backend", reason="no analog"),
        AgentTaskRef(module="Reporting", task="Dashboards", reason="low reliability"),
    ]


def _recovery_script():
    """search ×2 (parallel) → derive auth → stop."""
    return [
        [
            _reasoning("Search analogs for each flagged task."),
            _function_call(
                "search_budgets", "s1", {"query": "oauth backend", "filters": None}
            ),
            _function_call(
                "search_budgets", "s2", {"query": "reporting", "filters": None}
            ),
        ],
        [
            _function_call(
                "derive_task_hours",
                "d1",
                {
                    "module": "Auth",
                    "task": "OAuth backend",
                    "neighbors": [
                        {
                            "estimated_hours": 100,
                            "distance": 0.1,
                            "source_id": 1,
                            "budget_id": None,
                        },
                        {
                            "estimated_hours": 140,
                            "distance": 0.3,
                            "source_id": 2,
                            "budget_id": None,
                        },
                    ],
                },
            ),
        ],
        [_message()],
    ]


# --- phase 1: structure ---------------------------------------------------- #
def test_structure_agent_returns_tree_and_one_step_trace():
    parsed = AgentStructure(
        modules=[
            AgentModuleNode(
                name="Auth",
                tasks=[AgentTaskNode(name="OAuth backend"), AgentTaskNode(name="RBAC")],
            )
        ],
        confidence="high",
        reasoning="Standard SaaS shape.",
    )
    fake = _FakeResponses(parsed=parsed)
    structure, trace = asyncio.run(
        run_structure_agent(
            "a project brief", client=_FakeClient(fake), model="gpt-5-mini"
        )
    )

    assert [t.name for t in structure.modules[0].tasks] == ["OAuth backend", "RBAC"]
    assert fake.parse_calls and not fake.create_calls  # no tools in phase 1
    assert len(trace.steps) == 1
    assert trace.steps[0].tool == "propose_structure"
    assert "2 tasks" in trace.steps[0].observation
    assert trace.steps[0].reasoning_summary is not None
    assert fake.parse_calls[0]["reasoning"] == {"effort": "medium", "summary": "auto"}


def test_reasoning_controls_are_omitted_for_non_reasoning_models():
    """gpt-4o rejects the ``reasoning`` parameter with a 400, so it must not be sent."""
    parsed = AgentStructure(
        modules=[AgentModuleNode(name="Auth", tasks=[AgentTaskNode(name="RBAC")])],
        confidence="high",
        reasoning="Standard SaaS shape.",
    )
    fake = _FakeResponses(parsed=parsed)
    asyncio.run(
        run_structure_agent("a project brief", client=_FakeClient(fake), model="gpt-4o")
    )
    assert "reasoning" not in fake.parse_calls[0]

    run, recovery_fake = _run_recovery(_recovery_script(), model="gpt-4o")
    assert recovery_fake.create_calls
    assert all("reasoning" not in call for call in recovery_fake.create_calls)

# --- phase 2: hours recovery ----------------------------------------------- #
def test_recovery_runs_search_then_derive_and_captures_derivations():
    run, fake = _run_recovery(_recovery_script())

    tools = [s.tool for s in run.trace.steps]
    assert tools.count("search_budgets") == 2
    assert "derive_task_hours" in tools
    assert run.stopped_reason == "completed"
    # Parallel calls of one turn share the turn's reasoning via a pointer.
    assert "parallel tool call" in run.trace.steps[1].reasoning_summary

    assert len(run.derivations) == 1
    d = run.derivations[0]
    expected_hours, expected_reliability, _ = distance_weighted_consensus(
        [(100, 0.1), (140, 0.3)]
    )
    assert (d.module, d.task, d.has_match) == ("Auth", "OAuth backend", True)
    assert (d.estimated_hours, d.reliability) == (expected_hours, expected_reliability)

    # The second round-trip echoes one output per call_id of the first turn.
    second_input = fake.create_calls[1]["input"]
    assert {item["call_id"] for item in second_input} == {"s1", "s2"}
    assert fake.create_calls[1]["previous_response_id"] == "resp_1"


def test_recovery_empty_flagged_list_short_circuits():
    run, fake = _run_recovery([], flagged=[])

    assert run.iterations == 0
    assert run.derivations == []
    assert not fake.create_calls


def test_recovery_max_iterations_safeguard_stops_loop():
    never_stops = [
        [_function_call("search_budgets", "x", {"query": "loop", "filters": None})]
    ]
    run, _ = _run_recovery(never_stops, max_iterations=3)

    assert run.stopped_reason == "max_iterations"
    assert run.iterations == 3


def test_recovery_bad_tool_args_become_error_observations():
    script = [
        [
            _function_call("derive_task_hours", "d1", {"module": "M"})
        ],  # missing task/neighbors
        [_message()],
    ]
    run, _ = _run_recovery(script)

    assert run.trace.steps[0].tool == "derive_task_hours"
    assert "error" in run.trace.steps[0].observation.lower()
    assert run.derivations == []


def test_recovery_derive_without_neighbors_is_not_a_match():
    script = [
        [
            _function_call(
                "derive_task_hours", "d1", {"module": "M", "task": "T", "neighbors": []}
            )
        ],
        [_message()],
    ]
    run, _ = _run_recovery(script)

    assert run.derivations[0].has_match is False
    assert run.derivations[0].estimated_hours is None
