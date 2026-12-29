import asyncio

from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from structlog.testing import capture_logs

from app.main import RequestMetricsMiddleware, app
from app.observability import begin_request, end_request, record_llm_call
from app.services.llm_wrapper import LLMWrapper


def test_concurrent_requests_keep_worker_usage_isolated() -> None:
    async def request(tokens: int) -> dict:
        token = begin_request()
        try:
            await asyncio.gather(*[
                asyncio.to_thread(
                    record_llm_call, tokens_in=tokens, tokens_out=2, cost_usd=0.01,
                )
                for _ in range(10)
            ])
        finally:
            metrics = end_request(token)
        return metrics.as_dict()

    async def run() -> list[dict]:
        return list(await asyncio.gather(request(5), request(10)))

    first, second = asyncio.run(run())
    assert first["prompt_tokens"] == 50
    assert second["prompt_tokens"] == 100
    assert first["completion_tokens"] == second["completion_tokens"] == 20
    assert first["llm_calls"] == second["llm_calls"] == 10
    assert first["cost_usd"] == second["cost_usd"] == 0.1


def test_middleware_includes_stream_completion_and_preserves_correlation() -> None:
    api = FastAPI()
    api.add_middleware(RequestMetricsMiddleware)

    @api.get("/estimate")
    def estimate():
        def chunks():
            yield "first"
            record_llm_call(tokens_in=100, tokens_out=50, cost_usd=0.000045)
            yield "second"
        return StreamingResponse(chunks())

    with capture_logs() as logs:
        response = TestClient(api).get("/estimate", headers={"X-Request-ID": "stream-id"})

    events = [entry for entry in logs if entry["event"] == "request_completed"]
    assert response.text == "firstsecond"
    assert response.headers["X-Request-ID"] == "stream-id"
    assert len(events) == 1
    assert events[0]["request_id"] == "stream-id"
    assert events[0]["status"] == 200
    assert events[0]["total_tokens"] == 150
    assert events[0]["cost_usd"] == 0.000045


def test_api_key_rejection_is_measured_before_estimation_runs() -> None:
    with capture_logs() as logs:
        response = TestClient(app).post(
            "/v1/estimate/from-transcript", json={"transcript": "x" * 100},
            headers={"X-Request-ID": "rejected-id"},
        )

    assert response.status_code == 401
    events = [entry for entry in logs if entry["event"] == "request_completed"]
    assert len(events) == 1
    assert events[0]["request_id"] == "rejected-id"
    assert events[0]["status"] == 401
    assert events[0]["llm_calls"] == 0
    assert events[0]["cost_usd"] == 0


def test_unhandled_failure_is_logged_as_500() -> None:
    api = FastAPI()
    api.add_middleware(RequestMetricsMiddleware)

    @api.get("/estimate")
    def estimate():
        raise RuntimeError("internal failure")

    with capture_logs() as logs:
        response = TestClient(api, raise_server_exceptions=False).get("/estimate")

    assert response.status_code == 500
    events = [entry for entry in logs if entry["event"] == "request_completed"]
    assert len(events) == 1
    assert events[0]["status"] == 500


def test_health_never_calls_the_model_or_emits_request_metrics(monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        raise AssertionError("health must not call the model")

    for name in ("complete", "complete_structured", "complete_structured_chat", "complete_stream"):
        monkeypatch.setattr(LLMWrapper, name, forbidden)
    with capture_logs() as logs:
        response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"
    assert not any(entry["event"] == "request_completed" for entry in logs)
