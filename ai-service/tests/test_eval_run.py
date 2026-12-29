"""Unit tests for the deployed-service evaluation harness."""

import json
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pytest

from eval import run_eval
from eval.run_eval import (
    build_headers,
    call_estimate,
    evaluate_case,
    load_golden_set,
    summarise,
)


def test_load_golden_set_is_valid_and_has_abstention() -> None:
    cases = load_golden_set()

    assert len(cases) >= 5
    assert len({case["id"] for case in cases}) == len(cases)
    assert any(case["expect_abstention"] for case in cases)


def test_estimation_passes_inside_range_and_expected_source() -> None:
    case = {
        "id": "case-1",
        "difficulty": "easy",
        "expected_engineer_days": 75,
        "acceptable_range": [45, 120],
        "expect_abstention": False,
        "expected_sources_include": ["TASK-2022-0001"],
    }
    body = {
        "total_engineer_days": 89,
        "confidence": "high",
        "modules": [
            {
                "tasks": [
                    {
                        "grounded": True,
                        "sources": [
                            {"document_id": "TASK-2022-0001", "chunk_id": "chunk-1"}
                        ],
                    }
                ]
            }
        ],
    }

    evaluation = evaluate_case(case, {"status": 200, "body": body, "latency_ms": 10})

    assert evaluation["passed"] is True
    assert evaluation["within_range"] is True
    assert evaluation["sources_pass"] is True
    assert evaluation["citation_validity"] is True


def test_estimation_outside_range_fails_even_with_source() -> None:
    case = {
        "id": "case-2",
        "expected_engineer_days": 75,
        "acceptable_range": [45, 120],
        "expect_abstention": False,
        "expected_sources_include": [],
    }
    body = {"total_engineer_days": 300, "confidence": "high", "modules": []}

    evaluation = evaluate_case(case, {"status": 200, "body": body, "latency_ms": 10})

    assert evaluation["passed"] is False
    assert evaluation["within_range"] is False


def test_expected_source_is_reported_separately_from_range_pass() -> None:
    case = {
        "id": "case-3",
        "expected_engineer_days": 75,
        "acceptable_range": [45, 120],
        "expect_abstention": False,
        "expected_sources_include": ["TASK-2022-0001"],
    }
    body = {"total_engineer_days": 89, "confidence": "high", "modules": []}

    evaluation = evaluate_case(case, {"status": 200, "body": body, "latency_ms": 10})

    assert evaluation["passed"] is True
    assert evaluation["sources_pass"] is False


def test_abstention_requires_insufficient_confidence_and_no_number() -> None:
    case = {"id": "case-abstain", "expect_abstention": True}

    passed = evaluate_case(
        case,
        {
            "status": 200,
            "body": {"total_engineer_days": None, "confidence": "insufficient", "modules": []},
            "latency_ms": 10,
        },
    )
    invented = evaluate_case(
        case,
        {
            "status": 200,
            "body": {"total_engineer_days": 250, "confidence": "low", "modules": [{}]},
            "latency_ms": 10,
        },
    )

    assert passed["passed"] is True
    assert invented["passed"] is False


def test_call_estimate_sends_transcript_without_idempotency_key() -> None:
    seen: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["json"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={"total_engineer_days": 75, "confidence": "high", "modules": []},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(base_url="http://service.test", transport=transport) as client:
        result = call_estimate(
            client,
            {"transcript": "x" * 100},
            timeout=1,
        )

    assert seen["path"] == "/v1/estimate/from-transcript"
    assert seen["json"] == {"transcript": "x" * 100}
    assert result["status"] == 200


def test_build_headers_includes_only_configured_secrets(monkeypatch) -> None:
    monkeypatch.setenv("AI_SERVICE_TOKEN", "outer-secret")
    monkeypatch.setenv("ESTIMATE_API_KEY", "estimate-secret")

    headers = build_headers()

    assert headers["X-Service-Token"] == "outer-secret"
    assert headers["X-API-Key"] == "estimate-secret"


def test_summary_reports_range_abstention_and_pass_counts() -> None:
    report = summarise(
        [
            {
                "id": "estimate",
                "type": "estimation",
                "passed": True,
                "within_range": True,
                "abs_error": 10,
                "latency_ms": 100,
                "citation_validity": True,
                "sources_pass": True,
            },
            {
                "id": "abstain",
                "type": "abstention",
                "passed": True,
                "latency_ms": 200,
            },
        ]
    )

    assert report["within_range_rate"] == 1.0
    assert report["abstention_correct"] is True
    assert report["mean_absolute_error"] == 10
    assert report["cases_passed"] == 2


def test_summary_aggregates_mixed_verdicts_and_ignores_missing_errors() -> None:
    evaluations = [
        {
            "type": "estimation", "passed": True, "within_range": True,
            "abs_error": 10, "latency_ms": 100,
        },
        {
            "type": "estimation", "passed": False, "within_range": False,
            "abs_error": 30, "latency_ms": 200,
        },
        {
            "type": "estimation", "passed": False, "within_range": False,
            "abs_error": None, "latency_ms": 300,
        },
        {"type": "abstention", "passed": True, "latency_ms": 400},
        {"type": "abstention", "passed": False, "latency_ms": 500},
        {"type": "error", "passed": False, "latency_ms": 600},
    ]

    metrics = summarise(evaluations)

    assert metrics["within_range_rate"] == pytest.approx(1 / 3)
    assert metrics["mean_absolute_error"] == 20
    assert metrics["abstention_correct"] is False
    assert metrics["mean_latency_ms"] == 350
    assert metrics["cases_total"] == 6
    assert metrics["cases_passed"] == 2


@pytest.mark.parametrize("evaluations", [
    [],
    [{"type": "error", "passed": False, "latency_ms": 100}],
])
def test_summary_does_not_report_success_without_evaluated_cases(evaluations) -> None:
    metrics = summarise(evaluations)

    assert metrics["within_range_rate"] is None
    assert metrics["mean_absolute_error"] is None
    assert metrics["abstention_correct"] is None
    assert metrics["mean_latency_ms"] == (100 if evaluations else None)


@pytest.mark.parametrize("predicted, expected_exit", [(75, 0), (150, 1)])
def test_main_runs_cases_and_persists_metrics_for_each_execution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    predicted: int,
    expected_exit: int,
) -> None:
    cases = [
        {
            "id": "estimate", "transcript": "x" * 100,
            "expected_engineer_days": 75, "acceptable_range": [45, 120],
        },
        {"id": "abstain", "transcript": "y" * 100, "expect_abstention": True},
    ]
    monkeypatch.setattr(run_eval, "load_golden_set", lambda path: cases)
    timestamps = iter([
        datetime(2026, 12, 28, 12, 0, 0, 1, tzinfo=timezone.utc),
        datetime(2026, 12, 28, 12, 0, 0, 2, tzinfo=timezone.utc),
        datetime(2026, 12, 28, 12, 0, 0, 3, tzinfo=timezone.utc),
        datetime(2026, 12, 28, 12, 0, 0, 4, tzinfo=timezone.utc),
    ])

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return next(timestamps)

    monkeypatch.setattr(run_eval, "datetime", Clock)

    def handler(request: httpx.Request) -> httpx.Response:
        transcript = json.loads(request.content)["transcript"]
        body = (
            {"total_engineer_days": predicted, "confidence": "high", "modules": []}
            if transcript.startswith("x")
            else {"total_engineer_days": None, "confidence": "insufficient", "modules": []}
        )
        return httpx.Response(200, json=body)

    client_class = httpx.Client
    monkeypatch.setattr(
        run_eval.httpx, "Client",
        lambda **kwargs: client_class(**kwargs, transport=httpx.MockTransport(handler)),
    )
    output = tmp_path / "reports"
    arguments = ["--base-url", "http://service.test", "--out", str(output)]

    assert run_eval.main(arguments) == expected_exit
    assert run_eval.main(arguments) == expected_exit

    reports = sorted(output.glob("report-*.json"))
    assert len(reports) == 2
    for path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report["metrics"]
        assert metrics["within_range_rate"] == (1 if expected_exit == 0 else 0)
        assert metrics["mean_absolute_error"] == abs(predicted - 75)
        assert metrics["abstention_correct"] is True
        assert metrics["mean_latency_ms"] == pytest.approx(
            sum(case["latency_ms"] for case in report["cases"]) / 2
        )
        assert len(report["cases"]) == 2
    stdout = capsys.readouterr().out
    assert "mean_absolute_error" in stdout
    assert "mean_latency_ms" in stdout
    assert "engineer-days" in stdout
    assert "n/a" in stdout
