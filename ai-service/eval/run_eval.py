#!/usr/bin/env python3
"""Run the golden estimation set against the deployed AI service.

This harness evaluates the real model and deliberately has no mock provider.
It is paid, non-deterministic and should not gate ordinary commits.

Usage:
    uv run python eval/run_eval.py --base-url http://localhost:8000
    uv run python eval/run_eval.py --limit 1
    uv run python eval/run_eval.py --case case-006-avionics-certification-no-precedent
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_GOLDEN_SET = EVAL_DIR / "golden_set.json"
DEFAULT_REPORTS_DIR = EVAL_DIR / "reports"
ENDPOINT = "/v1/estimate/from-transcript"
MAX_CALLS_PER_MINUTE = 8


def load_golden_set(path: Path | str = DEFAULT_GOLDEN_SET) -> list[dict[str, Any]]:
    """Load and sanity-check the golden set."""
    target = Path(path)
    cases = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(cases, list) or not cases:
        raise ValueError(f"{target}: expected a non-empty list of cases")

    seen: set[str] = set()
    for case in cases:
        case_id = case.get("id")
        if not case_id or case_id in seen:
            raise ValueError(f"{target}: missing or duplicated case id {case_id!r}")
        seen.add(case_id)
        if len(case.get("transcript", "")) < 100:
            raise ValueError(f"{case_id}: transcript must be at least 100 characters")
        if not case.get("expect_abstention"):
            low, high = case.get("acceptable_range") or (None, None)
            if low is None or high is None or low > high:
                raise ValueError(f"{case_id}: an estimation case needs a valid acceptable_range")

    if not any(case.get("expect_abstention") for case in cases):
        raise ValueError(f"{target}: the golden set must contain at least one abstention case")
    return cases


def build_headers() -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    token = os.environ.get("AI_SERVICE_TOKEN")
    api_key = os.environ.get("ESTIMATE_API_KEY")
    if token:
        headers["X-Service-Token"] = token
    if api_key:
        headers["X-API-Key"] = api_key
    return headers


def call_estimate(
    client: httpx.Client,
    case: dict[str, Any],
    *,
    timeout: float,
) -> dict[str, Any]:
    """POST one fresh transcript and measure latency."""
    started = time.perf_counter()
    try:
        response = client.post(
            ENDPOINT,
            json={"transcript": case["transcript"]},
            timeout=timeout,
        )
    except httpx.HTTPError as exc:
        return {
            "status": 0,
            "body": {},
            "latency_ms": (time.perf_counter() - started) * 1000,
            "transport_error": f"{type(exc).__name__}: {exc}",
        }

    latency_ms = (time.perf_counter() - started) * 1000
    try:
        body = response.json()
    except ValueError:
        body = {"raw": response.text[:500]}
    return {"status": response.status_code, "body": body, "latency_ms": latency_ms}


def _source_document_ids(body: dict[str, Any]) -> set[str]:
    ids: set[str] = set()
    for module in body.get("modules") or []:
        for task in module.get("tasks") or []:
            for source in task.get("sources") or []:
                document_id = source.get("document_id")
                if document_id:
                    ids.add(document_id)
    return ids


def _citation_validity(body: dict[str, Any]) -> bool | None:
    modules = body.get("modules") or []
    tasks = [
        task
        for module in modules
        for task in (module.get("tasks") or [])
    ]
    if not tasks:
        return None
    return all(
        bool(task.get("sources")) if task.get("grounded") else not task.get("sources")
        for task in tasks
    )


def evaluate_case(case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Compare one response against the golden-case definition of good."""
    body = result["body"] if isinstance(result.get("body"), dict) else {}
    base: dict[str, Any] = {
        "id": case["id"],
        "difficulty": case.get("difficulty", "unknown"),
        "status": result["status"],
        "latency_ms": round(result["latency_ms"], 1),
        "confidence": body.get("confidence"),
    }

    if result["status"] != 200:
        detail = result.get("transport_error") or str(body)[:200]
        return {**base, "type": "error", "passed": False, "detail": detail}

    predicted = body.get("total_engineer_days")
    confidence = body.get("confidence")

    if case.get("expect_abstention"):
        abstained = (
            confidence == "insufficient"
            and predicted is None
            and not (body.get("modules") or [])
        )
        return {
            **base,
            "type": "abstention",
            "passed": abstained,
            "predicted": predicted,
            "detail": (
                "abstained correctly"
                if abstained
                else f"answered {predicted} engineer-days with confidence={confidence!r}"
            ),
        }

    low, high = case["acceptable_range"]
    within_range = predicted is not None and low <= predicted <= high
    expected = case.get("expected_engineer_days")
    abs_error = (
        abs(predicted - expected)
        if predicted is not None and expected is not None
        else None
    )
    expected_sources = set(case.get("expected_sources_include") or [])
    source_ids = _source_document_ids(body)
    sources_pass = expected_sources.issubset(source_ids)

    return {
        **base,
        "type": "estimation",
        "passed": within_range,
        "predicted": predicted,
        "expected": expected,
        "acceptable_range": [low, high],
        "within_range": within_range,
        "abs_error": abs_error,
        "expected_sources": sorted(expected_sources),
        "source_document_ids": sorted(source_ids),
        "sources_pass": sources_pass,
        "citation_validity": _citation_validity(body),
        "detail": (
            (
                "within range"
                if sources_pass
                else f"within range; missing sources: {sorted(expected_sources - source_ids)}"
            )
            if within_range
            else f"{predicted} outside [{low}, {high}]"
            if predicted is not None and not within_range
            else f"missing sources: {sorted(expected_sources - source_ids)}"
            if not sources_pass
            else f"no number (confidence={confidence!r})"
        ),
    }


def summarise(evaluations: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate case verdicts; unavailable measurements stay null, not zero."""
    estimations = [evaluation for evaluation in evaluations if evaluation["type"] == "estimation"]
    abstentions = [evaluation for evaluation in evaluations if evaluation["type"] == "abstention"]
    errors = [
        evaluation["abs_error"]
        for evaluation in estimations
        if evaluation.get("abs_error") is not None
    ]
    latencies = [evaluation["latency_ms"] for evaluation in evaluations]
    citation_flags = [
        evaluation["citation_validity"]
        for evaluation in estimations
        if evaluation.get("citation_validity") is not None
    ]
    source_flags = [
        evaluation["sources_pass"]
        for evaluation in estimations
        if evaluation.get("sources_pass") is not None
    ]

    return {
        "within_range_rate": (
            len([evaluation for evaluation in estimations if evaluation["within_range"]])
            / len(estimations)
            if estimations
            else None
        ),
        "mean_absolute_error": sum(errors) / len(errors) if errors else None,
        "abstention_correct": (
            all(evaluation["passed"] for evaluation in abstentions)
            if abstentions
            else None
        ),
        "mean_latency_ms": sum(latencies) / len(latencies) if latencies else None,
        "p95_latency_ms": _percentile(latencies, 95),
        "source_inclusion_rate": (
            len([flag for flag in source_flags if flag]) / len(source_flags)
            if source_flags
            else None
        ),
        "citation_validity_rate": (
            len([flag for flag in citation_flags if flag]) / len(citation_flags)
            if citation_flags
            else None
        ),
        "cases_total": len(evaluations),
        "cases_passed": len([evaluation for evaluation in evaluations if evaluation["passed"]]),
    }


def _percentile(values: list[float], pct: int) -> float | None:
    if not values:
        return None
    if len(values) == 1:
        return round(values[0], 1)
    ordered = sorted(values)
    rank = max(1, min(len(ordered), int(round(pct / 100 * len(ordered) + 0.5))))
    return round(ordered[rank - 1], 1)


def _throttle(call_times: list[float]) -> None:
    recent = [timestamp for timestamp in call_times if time.monotonic() - timestamp < 60]
    if len(recent) >= MAX_CALLS_PER_MINUTE:
        wait = 60 - (time.monotonic() - recent[0]) + 1
        if wait > 0:
            time.sleep(wait)


def run(
    cases: list[dict[str, Any]],
    *,
    base_url: str,
    timeout: float,
    verbose: bool = True,
) -> dict[str, Any]:
    evaluations: list[dict[str, Any]] = []
    call_times: list[float] = []
    started_at = datetime.now(timezone.utc)

    with httpx.Client(base_url=base_url.rstrip("/"), headers=build_headers()) as client:
        for index, case in enumerate(cases, start=1):
            _throttle(call_times)
            if verbose:
                print(f"[{index}/{len(cases)}] {case['id']}...")
            call_times.append(time.monotonic())
            result = call_estimate(client, case, timeout=timeout)
            evaluation = evaluate_case(case, result)
            evaluations.append(evaluation)
            if verbose:
                mark = "PASS" if evaluation["passed"] else "FAIL"
                print(f"  {mark}  {evaluation['type']:11s} {evaluation['detail']}")

    return {
        "started_at": started_at.isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "base_url": base_url,
        "endpoint": ENDPOINT,
        "metrics": summarise(evaluations),
        "cases": evaluations,
    }


def _print_report(report: dict[str, Any]) -> None:
    metrics = report["metrics"]

    def fmt(value: Any, suffix: str = "", *, pct: bool = False) -> str:
        if value is None:
            return "n/a"
        if isinstance(value, bool):
            return "yes" if value else "no"
        return f"{value * 100:.0f}%" if pct else f"{value:.1f}{suffix}"

    print("\nMetrics")
    print(f"  within_range_rate       {fmt(metrics['within_range_rate'], pct=True)}")
    print(f"  mean_absolute_error     {fmt(metrics['mean_absolute_error'], ' engineer-days')}")
    print(f"  abstention_correct      {fmt(metrics['abstention_correct'])}")
    print(f"  mean_latency_ms         {fmt(metrics['mean_latency_ms'], ' ms')}")
    print(f"  p95_latency_ms          {fmt(metrics['p95_latency_ms'], ' ms')}")
    print(f"  source_inclusion_rate   {fmt(metrics['source_inclusion_rate'], pct=True)}")
    print(f"  citation_validity_rate  {fmt(metrics['citation_validity_rate'], pct=True)}")
    print(f"\n{metrics['cases_passed']}/{metrics['cases_total']} cases passed")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--base-url", default=os.environ.get("EVAL_BASE_URL", "http://localhost:8000"))
    parser.add_argument("--golden-set", default=str(DEFAULT_GOLDEN_SET))
    parser.add_argument("--out", default=str(DEFAULT_REPORTS_DIR))
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--case", default=None)
    args = parser.parse_args(argv)

    cases = load_golden_set(args.golden_set)
    if args.case:
        cases = [case for case in cases if case["id"] == args.case]
        if not cases:
            print(f"no case with id {args.case!r}", file=os.sys.stderr)
            return 2
    if args.limit:
        cases = cases[: args.limit]

    print(f"Evaluation - {len(cases)} case(s) against {args.base_url}{ENDPOINT}")
    report = run(cases, base_url=args.base_url, timeout=args.timeout)
    metrics = report["metrics"]
    _print_report(report)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.fromisoformat(report["started_at"]).strftime("%Y%m%dT%H%M%S%fZ")
    out_path = out_dir / f"report-{stamp}.json"
    with out_path.open("x", encoding="utf-8") as output:
        output.write(json.dumps(report, indent=2))
    print(f"report -> {out_path}")

    return 0 if metrics["cases_passed"] == metrics["cases_total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
