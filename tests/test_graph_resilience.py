"""Graph parallelism, resilience (retry / timeout / fallback / breaker) and HITL.

Network-free, like ``test_graph.py`` (whose fakes are reused): scripted LLM wrapper,
fake retrieval backend, ``MemorySaver``. Retry backoff is shrunk to ~0 so the suite
stays fast.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, RetryPolicy

from app.config import get_settings
from app.graph.build import build_graph, resume_graph, run_graph
from app.graph.resilience import is_transient
from app.graph.schemas import ComponentModel, ConsolidatedEstimate
from app.graph.state import merge_budget_matches
from tests.test_graph import TRANSCRIPT, _estimate, _FakeWrapper, _wire

THREE = [
    ComponentModel(name="Backend", category="backend"),
    ComponentModel(name="Mobile", category="mobile"),
    ComponentModel(name="ERP sync", category="integration"),
]
HOURS = {"Backend": [80], "Mobile": [160], "ERP sync": [240]}
GOOD = _estimate(("Backend", 10), ("Mobile", 20), ("ERP sync", 30), total=60)


def _wrapper(components=THREE, estimate=GOOD) -> _FakeWrapper:
    return _FakeWrapper(requirements=["a"], components=components, estimate=estimate)


def _settings(monkeypatch, **overrides):
    """Patch the settings seen by the graph builder, nodes and resilience helpers."""
    patched = get_settings().model_copy(update=overrides)
    for module in ("app.graph.build", "app.graph.nodes", "app.graph.resilience"):
        monkeypatch.setattr(f"{module}.get_settings", lambda: patched)
    return patched


def _fast_retry(monkeypatch, attempts: int = 3):
    monkeypatch.setattr(
        "app.graph.build.retry_policy",
        lambda settings=None: RetryPolicy(
            initial_interval=0.001,
            max_attempts=attempts,
            jitter=False,
            retry_on=is_transient,
        ),
    )


def _run(graph, thread_id: str = "t1") -> dict:
    return asyncio.run(run_graph(graph, transcript=TRANSCRIPT, estimation_id=thread_id))


def _slow_backend_factory(delay: float, tracker: dict):
    def _make(*_a, **_k):
        async def _backend(query, sectors):
            tracker["active"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["active"])
            try:
                await asyncio.sleep(delay)
            finally:
                tracker["active"] -= 1
            name = query.split(" (")[0]
            return [{"budget_id": f"B-{name}", "estimated_hours": h, "distance": 0.1}
                    for h in HOURS[name]]

        return _backend

    return _make


def _flaky_backend_factory(failures: dict[str, int], calls: dict[str, int], error=ConnectionError):
    def _make(*_a, **_k):
        async def _backend(query, sectors):
            name = query.split(" (")[0]
            calls[name] = calls.get(name, 0) + 1
            if calls[name] <= failures.get(name, 0):
                raise error("vector store unreachable")
            return [{"budget_id": f"B-{name}", "estimated_hours": h, "distance": 0.1}
                    for h in HOURS[name]]

        return _backend

    return _make


# --- Parallel fan-out ---------------------------------------------------------------


def test_search_components_run_in_parallel_and_match_the_sequential_result(monkeypatch):
    delay = 0.25

    def timed(parallel: bool):
        tracker = {"active": 0, "peak": 0}
        _wire(monkeypatch, _wrapper(), _slow_backend_factory(delay, tracker))
        graph = build_graph(MemorySaver(), search_parallel=parallel)
        started = time.perf_counter()
        state = _run(graph)
        return time.perf_counter() - started, tracker["peak"], state

    parallel_s, parallel_peak, parallel_state = timed(True)
    sequential_s, sequential_peak, sequential_state = timed(False)

    assert sequential_peak == 1 and parallel_peak == 3
    assert sequential_s >= 3 * delay
    assert parallel_s < sequential_s - delay  # ≈ one branch long, not three
    key = lambda m: (m["component"], m["amount"])  # noqa: E731
    assert sorted(parallel_state["budget_matches"], key=key) == sorted(
        sequential_state["budget_matches"], key=key
    )
    assert parallel_state["status"] == sequential_state["status"] == "validated"


def test_fan_out_respects_the_concurrency_cap(monkeypatch):
    tracker = {"active": 0, "peak": 0}
    _settings(monkeypatch, GRAPH_SEARCH_MAX_CONCURRENCY=2)
    _wire(monkeypatch, _wrapper(), _slow_backend_factory(0.05, tracker))

    _run(build_graph(MemorySaver(), search_parallel=True))

    assert tracker["peak"] == 2


def test_no_components_skips_the_fan_out_instead_of_stalling(monkeypatch):
    _wire(monkeypatch, _wrapper(components=[], estimate=_estimate(total=None)),
          _flaky_backend_factory({}, {}))

    state = _run(build_graph(MemorySaver(), search_parallel=True))

    assert state["status"] == "needs_review"
    assert not state.get("budget_matches")


def test_budget_matches_reducer_replaces_a_components_matches():
    first = [{"component": "A", "reference_budget_id": "1", "amount": 8.0, "distance": 0.1},
             {"component": "B", "reference_budget_id": "2", "amount": 16.0, "distance": 0.1}]
    retried = [{"component": "A", "reference_budget_id": "1", "amount": 8.0, "distance": 0.1}]

    merged = merge_budget_matches(first, retried)

    assert [m["component"] for m in merged] == ["B", "A"]
    assert merge_budget_matches(None, None) == []


# --- Retries, timeouts, fallbacks, circuit breaker ----------------------------------


def test_transient_search_failure_is_retried_per_branch_then_succeeds(monkeypatch):
    calls: dict[str, int] = {}
    _fast_retry(monkeypatch)
    _wire(monkeypatch, _wrapper(), _flaky_backend_factory({"Mobile": 2}, calls))

    state = _run(build_graph(MemorySaver(), search_parallel=True))

    assert calls == {"Backend": 1, "Mobile": 3, "ERP sync": 1}
    assert {m["component"] for m in state["budget_matches"]} == {"Backend", "Mobile", "ERP sync"}
    assert not state.get("errors")
    assert state["status"] == "validated"


def test_exhausted_search_retries_soft_fail_only_that_component(monkeypatch):
    calls: dict[str, int] = {}
    wrapper = _wrapper()
    _fast_retry(monkeypatch)
    _wire(monkeypatch, wrapper, _flaky_backend_factory({"Mobile": 99}, calls))

    state = _run(build_graph(MemorySaver(), search_parallel=True))

    assert calls["Mobile"] == 3
    assert {m["component"] for m in state["budget_matches"]} == {"Backend", "ERP sync"}
    assert any(e.startswith("search_budgets failed for 'Mobile'") for e in state["errors"])
    assert state["status"] == "needs_review"
    # The failed branch's handler rejoined the fan-out: ONE consolidation, not two.
    assert [c["model"] for c in wrapper.calls].count("ConsolidatedEstimate") == 1


def test_non_transient_search_error_is_not_retried(monkeypatch):
    calls: dict[str, int] = {}
    _fast_retry(monkeypatch)
    _wire(monkeypatch, _wrapper(), _flaky_backend_factory({"Mobile": 99}, calls, error=ValueError))

    state = _run(build_graph(MemorySaver(), search_parallel=True))

    assert calls["Mobile"] == 1
    assert any("Mobile" in e for e in state["errors"])


def test_search_timeout_soft_fails_the_branch(monkeypatch):
    _settings(monkeypatch, GRAPH_SEARCH_TIMEOUT_S=0.1)
    _fast_retry(monkeypatch, attempts=1)

    def _make(*_a, **_k):
        async def _backend(query, sectors):
            if query.startswith("Mobile"):
                await asyncio.sleep(5)
            name = query.split(" (")[0]
            return [{"budget_id": "B", "estimated_hours": HOURS[name][0], "distance": 0.1}]

        return _backend

    _wire(monkeypatch, _wrapper(), _make)
    started = time.perf_counter()

    state = _run(build_graph(MemorySaver(), search_parallel=True))

    assert time.perf_counter() - started < 3
    assert any(e.startswith("search_budgets failed for 'Mobile'") for e in state["errors"])
    assert {m["component"] for m in state["budget_matches"]} == {"Backend", "ERP sync"}


def test_open_retrieval_circuit_fails_fast_without_calling_the_backend(monkeypatch):
    calls: dict[str, int] = {}
    _settings(monkeypatch, GRAPH_BREAKER_FAILURE_THRESHOLD=1)
    _wire(monkeypatch, _wrapper(), _flaky_backend_factory({n: 99 for n in HOURS}, calls))

    state = _run(build_graph(MemorySaver(), search_parallel=False))

    assert calls == {"Backend": 1}  # the first failure opened the circuit
    assert sum("is open" in e for e in state["errors"]) == 2


class _Scripted(_FakeWrapper):
    """Fails ``complete_structured`` per (response model, model) via ``fail``."""

    def __init__(self, *args, fail, **kwargs):
        super().__init__(*args, **kwargs)
        self._fail = fail
        self.attempts: list[tuple[str, str]] = []

    def complete_structured(self, *, response_model, model_override=None, **kwargs):
        self.attempts.append((response_model.__name__, model_override))
        error = self._fail(response_model, model_override, len(self.attempts))
        if error:
            raise error
        return super().complete_structured(
            response_model=response_model, model_override=model_override, **kwargs
        )


def _scripted(fail) -> _Scripted:
    return _Scripted(requirements=["a"], components=THREE, estimate=GOOD, fail=fail)


def test_transient_llm_error_is_retried_with_the_same_model(monkeypatch):
    primary = get_settings().GRAPH_GENERATION_MODEL
    _fast_retry(monkeypatch)
    wrapper = _scripted(
        lambda model, name, n: ConnectionError("blip") if model is ConsolidatedEstimate and n < 4 else None
    )
    _wire(monkeypatch, wrapper, _flaky_backend_factory({}, {}))

    state = _run(build_graph(MemorySaver()))

    generate = [a for a in wrapper.attempts if a[0] == "ConsolidatedEstimate"]
    assert generate == [("ConsolidatedEstimate", primary)] * 2
    assert state["status"] == "validated" and not state.get("errors")


def test_generate_falls_back_to_the_fallback_model_after_retries(monkeypatch):
    settings = get_settings()
    _fast_retry(monkeypatch)
    wrapper = _scripted(
        lambda model, name, n: ConnectionError("down") if name == settings.GRAPH_GENERATION_MODEL
        and model is ConsolidatedEstimate else None
    )
    _wire(monkeypatch, wrapper, _flaky_backend_factory({}, {}))

    state = _run(build_graph(MemorySaver()))

    models = [m for r, m in wrapper.attempts if r == "ConsolidatedEstimate"]
    assert models == [settings.GRAPH_GENERATION_MODEL] * 3 + [settings.FALLBACK_MODEL]
    assert state["estimate"]["total_engineer_days"] == 60
    assert any("degraded to fallback model" in e for e in state["errors"])


def test_generate_degrades_to_a_deterministic_estimate_and_forces_review(monkeypatch):
    _fast_retry(monkeypatch)
    wrapper = _scripted(
        lambda model, name, n: ConnectionError("down") if model is ConsolidatedEstimate else None
    )
    _wire(monkeypatch, wrapper, _flaky_backend_factory({}, {}))

    state = _run(build_graph(MemorySaver()))

    # 80h/160h/240h references → 10d/20d/30d by the rounded-median method.
    days = {c["name"]: c["engineer_days"] for c in state["estimate"]["components"]}
    assert days == {"Backend": 10, "Mobile": 20, "ERP sync": 30}
    assert state["estimate"]["total_engineer_days"] == 60
    assert state["estimate"]["fallback"] == "deterministic"
    assert state["status"] == "needs_review"
    assert any("deterministic fallback" in e for e in state["errors"])


def test_open_llm_circuit_goes_straight_to_the_fallback_model(monkeypatch):
    settings = _settings(monkeypatch, GRAPH_BREAKER_FAILURE_THRESHOLD=1)
    _fast_retry(monkeypatch)
    # Primary (openai) fails once → its circuit opens; the retry is rejected unretried.
    wrapper = _scripted(
        lambda model, name, n: ConnectionError("down") if name == settings.GRAPH_EXTRACTION_MODEL else None
    )
    _wire(monkeypatch, wrapper, _flaky_backend_factory({}, {}))

    state = _run(build_graph(MemorySaver()))

    extraction_models = [m for r, m in wrapper.attempts if r == "RequirementsExtraction"]
    assert extraction_models == [settings.GRAPH_EXTRACTION_MODEL, settings.FALLBACK_MODEL]
    assert any(e.startswith("extract_requirements degraded") for e in state["errors"])
    assert state["status"] in {"validated", "needs_review"}  # ran to the end


# --- Human-in-the-loop on needs_review ----------------------------------------------

BAD = _estimate(("Backend", 10), ("Mobile", 20), ("ERP sync", 30), total=999)


def _hitl_graph(monkeypatch, estimate=BAD):
    _wire(monkeypatch, _wrapper(estimate=estimate), _flaky_backend_factory({}, {}))
    return build_graph(MemorySaver(), hitl=True)


def _config(thread_id="t1"):
    return {"configurable": {"thread_id": thread_id}}


def test_needs_review_run_pauses_at_the_human_gate(monkeypatch):
    graph = _hitl_graph(monkeypatch)

    _run(graph)

    snapshot = graph.get_state(_config())
    assert snapshot.next == ("human_review",)
    gate = snapshot.interrupts[0].value
    assert gate["gate"] == "validation_review"
    assert gate["estimate"]["total_engineer_days"] == 999
    assert any("does not match the sum" in i for i in gate["issues"])


def test_resume_applies_overrides_recomputes_the_total_and_validates(monkeypatch):
    graph = _hitl_graph(monkeypatch)
    paused = _run(graph)
    errors_while_paused = list(graph.get_state(_config()).values["errors"])

    decision = {
        "validated": True,
        "comment": "totals fixed",
        "estimate_overrides": {
            "components": [
                {"name": "Backend", "engineer_days": 10, "rationale": "ok"},
                {"name": "Mobile", "engineer_days": 20, "rationale": "ok"},
                {"name": "ERP sync", "engineer_days": 30, "rationale": "ok"},
            ]
        },
    }
    state = asyncio.run(resume_graph(graph, estimation_id="t1", decision=decision))

    assert paused.get("status") == "needs_review"
    assert state["status"] == "validated"
    assert state["estimate"]["total_engineer_days"] == 60
    assert state["review_decision"]["comment"] == "totals fixed"
    assert state["review_decision"]["remaining_issues"] == []
    # The node re-executes on resume; nothing may have been appended twice.
    assert state["errors"] == errors_while_paused
    assert graph.get_state(_config()).next == ()


def test_rejecting_keeps_needs_review_and_finishes(monkeypatch):
    graph = _hitl_graph(monkeypatch)
    _run(graph)

    state = asyncio.run(
        graph.ainvoke(Command(resume={"validated": False}), _config())
    )

    assert state["status"] == "needs_review"
    assert state["review_decision"]["validated"] is False
    assert graph.get_state(_config()).next == ()


def test_validated_runs_never_pause_even_with_hitl_on(monkeypatch):
    graph = _hitl_graph(monkeypatch, estimate=GOOD)

    state = _run(graph)

    assert state["status"] == "validated"
    assert graph.get_state(_config()).next == ()


def test_hitl_is_off_by_default(monkeypatch):
    _wire(monkeypatch, _wrapper(estimate=BAD), _flaky_backend_factory({}, {}))
    graph = build_graph(MemorySaver())

    state = _run(graph)

    assert state["status"] == "needs_review"
    assert graph.get_state(_config()).next == ()


@pytest.mark.parametrize(
    "exc,expected",
    [
        (ConnectionError("x"), True),
        (asyncio.TimeoutError(), True),
        (ValueError("x"), False),
        (RuntimeError("x"), False),
    ],
)
def test_is_transient_classification(exc, expected):
    assert is_transient(exc) is expected
