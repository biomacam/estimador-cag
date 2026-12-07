"""Review trigger and decision tests for the supervisor graph."""

from __future__ import annotations

from contextlib import nullcontext

import anyio

from app.config import Settings
from app.graph.supervisor import gate


def _settings(**overrides) -> Settings:
    settings = {
        "SUPERVISOR_CONFIDENCE_THRESHOLD": 0.6,
        "SUPERVISOR_MIN_GROUNDED_RATIO": 0.5,
    }
    settings.update(overrides)
    return Settings(_env_file=None, **settings)


def _healthy_state() -> dict:
    return {
        "confidence": 0.9,
        "out_of_range": False,
        "grounded_components": 2,
        "components": [
            {"name": "API", "category": "backend"},
            {"name": "App", "category": "mobile"},
        ],
        "estimate": {"total_engineer_days": 20},
    }


def test_review_triggers_are_independent_and_configurable():
    assert gate.review_reasons(_healthy_state(), _settings()) == []
    assert "confidence 0.31" in gate.review_reasons(
        {**_healthy_state(), "confidence": 0.31}, _settings()
    )[0]
    assert "plausible range" in gate.review_reasons(
        {**_healthy_state(), "out_of_range": True}, _settings()
    )[0]
    assert "0/2 components" in gate.review_reasons(
        {**_healthy_state(), "grounded_components": 0}, _settings()
    )[0]
    assert len(
        gate.review_reasons(
            {
                **_healthy_state(),
                "confidence": 0.1,
                "out_of_range": True,
                "grounded_components": 0,
            },
            _settings(),
        )
    ) == 3
    assert gate.review_reasons(
        {**_healthy_state(), "confidence": 0.8},
        _settings(SUPERVISOR_CONFIDENCE_THRESHOLD=0.9),
    )


def test_missing_validator_confidence_does_not_invent_a_review_signal():
    assert gate.review_reasons(
        {**_healthy_state(), "confidence": None}, _settings()
    ) == []


def test_review_gate_does_not_interrupt_a_healthy_estimate(monkeypatch):
    monkeypatch.setattr(
        gate,
        "get_settings",
        lambda: _settings(),
    )
    monkeypatch.setattr(
        gate.logfire,
        "span",
        lambda *_args, **_kwargs: nullcontext(),
    )

    async def run():
        return await gate.human_review_gate(_healthy_state())

    assert anyio.run(run) == {"needs_human_review": False, "review_reasons": []}


def test_adjust_rederives_the_headline_total():
    estimate, status = gate._apply_decision(
        {
            "estimate": {
                "components": [{"name": "API", "engineer_days": 10}],
                "total_engineer_days": 10,
            }
        },
        {
            "decision": "adjust",
            "estimate_overrides": {
                "components": [
                    {"name": "API", "engineer_days": 12},
                    {"name": "Mobile", "engineer_days": 8},
                ]
            },
        },
    )

    assert status == "validated"
    assert estimate["total_engineer_days"] == 20


def test_reject_keeps_the_original_estimate():
    original = {"total_engineer_days": 20}
    estimate, status = gate._apply_decision(
        {"estimate": original}, {"decision": "reject"}
    )

    assert status == "rejected"
    assert estimate == original
