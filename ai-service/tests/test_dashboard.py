import json

import pytest

from eval import dashboard


def _event(status: int = 200, latency: float = 100, cost: float = 0.001) -> dict:
    return {
        "event": "request_completed", "request_id": "request-1",
        "path": "/v1/estimate/from-transcript", "status": status,
        "latency_ms": latency, "cost_usd": cost,
        "prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "llm_calls": 1,
    }


def test_dashboard_parses_compose_logs_and_aggregates_non_200_errors() -> None:
    events = [
        _event(status, latency, cost)
        for status, latency, cost in (
            (200, 100, 0.001), (302, 200, 0.002), (422, 300, 0), (500, 400, 0.003),
        )
    ]
    health = {**_event(), "path": "/health"}
    lines = ["uvicorn access line", '{"event":"other"}', "request_completed not JSON"]
    lines += [f"ai-service | {json.dumps(event)}" for event in events + [health]]
    parsed = dashboard.parse_events(lines)
    report = dashboard.aggregate(parsed)
    overall = report["overall"]

    assert len(parsed) == 4
    assert overall["error_rate"] == 0.75
    assert overall["latency_mean_ms"] == 250
    assert overall["latency_p95_ms"] == 400
    assert overall["cost_mean_usd"] == pytest.approx(0.0015)
    assert overall["tokens_total"] == 600
    assert overall["llm_calls"] == 4
    assert report["by_path"]["/v1/estimate/from-transcript"] == overall
    assert len(report["recent_requests"]) == 4


def test_p95_uses_nearest_rank_not_rounded_rank() -> None:
    report = dashboard.aggregate([_event(latency=value) for value in range(1, 21)])
    assert report["overall"]["latency_p95_ms"] == 19


def test_dashboard_no_traffic_is_not_reported_as_healthy() -> None:
    report = dashboard.aggregate([])
    assert report["overall"]["error_rate"] is None
    assert report["overall"]["latency_p95_ms"] is None
    assert report["overall"]["cost_mean_usd"] is None
    assert "n/a" in dashboard.render_terminal(report)
    assert "n/a" in dashboard.render_html(report)


def test_dashboard_rejects_invalid_metrics_instead_of_silent_zero() -> None:
    with pytest.raises(ValueError, match="invalid latency_ms"):
        dashboard.parse_events([json.dumps({**_event(), "latency_ms": None})])


def test_dashboard_cli_writes_html_and_json_with_escaped_paths(tmp_path, capsys) -> None:
    event = {**_event(), "path": "/estimate/<script>alert(1)</script>"}
    log = tmp_path / "ai.log"
    log.write_text(json.dumps(event), encoding="utf-8")
    html_path = tmp_path / "reports" / "dashboard.html"
    json_path = tmp_path / "reports" / "dashboard.json"

    assert dashboard.main([
        "--log-file", str(log), "--html", str(html_path), "--json", str(json_path),
    ]) == 0

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["overall"]["latency_mean_ms"] == 100
    assert report["overall"]["cost_mean_usd"] == 0.001
    assert report["overall"]["error_rate"] == 0
    rendered = html_path.read_text(encoding="utf-8")
    assert "<script>alert(1)</script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "Latency p95" in rendered
    assert "$0.001000" in rendered
    assert "Error rate (non-200): 0.0%" in capsys.readouterr().out
