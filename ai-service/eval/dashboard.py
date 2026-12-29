#!/usr/bin/env python3
"""Monitor production request_completed logs: latency, token cost and errors.

    uv run python eval/dashboard.py --log-file ai.log --html eval/reports/dashboard.html
    uv run python eval/dashboard.py --log-file ai.log --json eval/reports/dashboard.json
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

EVENT = "request_completed"
HEALTH_PATHS = {"/health", "/health/ready"}


def parse_events(lines: Iterable[str]) -> list[dict[str, Any]]:
    """Ignore unrelated log lines; reject invalid metrics rather than invent zeros."""
    events: list[dict[str, Any]] = []
    for line in lines:
        if EVENT not in line:
            continue
        brace = line.find("{")
        if brace == -1:
            continue
        try:
            record = json.loads(line[brace:])
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict) or record.get("event") != EVENT:
            continue
        if record.get("path") in HEALTH_PATHS:
            continue
        for key in ("latency_ms", "cost_usd"):
            value = record.get(key)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{EVENT}: invalid {key}: {value!r}")
        for key in ("status", "prompt_tokens", "completion_tokens", "total_tokens", "llm_calls"):
            value = record.get(key)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{EVENT}: invalid {key}: {value!r}")
        events.append(record)
    return events


def percentile(values: list[float], pct: int) -> float | None:
    """Nearest-rank percentile, including a valid single-sample p95."""
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(pct / 100 * len(ordered))) - 1]


def _row(events: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [event["latency_ms"] for event in events]
    costs = [event["cost_usd"] for event in events]
    errors = sum(event["status"] != 200 for event in events)
    return {
        "requests": len(events),
        "errors": errors,
        "error_rate": errors / len(events) if events else None,
        "latency_mean_ms": sum(latencies) / len(latencies) if latencies else None,
        "latency_p95_ms": percentile(latencies, 95),
        "cost_mean_usd": sum(costs) / len(costs) if costs else None,
        "cost_total_usd": sum(costs),
        "tokens_total": sum(event["total_tokens"] for event in events),
        "llm_calls": sum(event["llm_calls"] for event in events),
    }


def aggregate(events: list[dict[str, Any]]) -> dict[str, Any]:
    events = [event for event in events if event.get("path") not in HEALTH_PATHS]
    by_path: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        by_path[str(event.get("path", "?"))].append(event)
    paths = {path: _row(rows) for path, rows in by_path.items()}
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "overall": _row(events),
        "by_path": dict(sorted(paths.items(), key=lambda item: -item[1]["requests"])),
        "recent_requests": [
            {key: event.get(key) for key in (
                "request_id", "path", "status", "latency_ms", "cost_usd", "total_tokens",
            )}
            for event in events[-60:]
        ],
    }


def _format(value: float | None, *, pct: bool = False, cost: bool = False) -> str:
    if value is None:
        return "n/a"
    if pct:
        return f"{value * 100:.1f}%"
    if cost:
        return f"${value:.6f}"
    return f"{value:.3f} ms"


def render_terminal(report: dict[str, Any]) -> str:
    overall = report["overall"]
    lines = [
        f"AI service - production signals ({report['generated_at']})",
        f"Requests: {overall['requests']}",
        f"Error rate (non-200): {_format(overall['error_rate'], pct=True)}",
        f"Latency mean: {_format(overall['latency_mean_ms'])}",
        f"Latency p95: {_format(overall['latency_p95_ms'])}",
        f"Cost / request: {_format(overall['cost_mean_usd'], cost=True)}",
        f"Cost total: {_format(overall['cost_total_usd'], cost=True)}",
        f"Tokens: {overall['tokens_total']} / LLM calls: {overall['llm_calls']}",
    ]
    if not overall["requests"]:
        lines.append(f"No {EVENT} events found; use production JSON logs with real traffic.")
    for path, row in report["by_path"].items():
        lines.append(
            f"{path}: {row['requests']} requests, "
            f"errors {_format(row['error_rate'], pct=True)}, "
            f"mean {_format(row['latency_mean_ms'])}, "
            f"p95 {_format(row['latency_p95_ms'])}, "
            f"cost/request {_format(row['cost_mean_usd'], cost=True)}"
        )
    return "\n".join(lines)


def render_html(report: dict[str, Any]) -> str:
    overall = report["overall"]
    cards = [
        ("Requests", str(overall["requests"])),
        ("Error rate (non-200)", _format(overall["error_rate"], pct=True)),
        ("Latency mean", _format(overall["latency_mean_ms"])),
        ("Latency p95", _format(overall["latency_p95_ms"])),
        ("Cost / request", _format(overall["cost_mean_usd"], cost=True)),
    ]
    card_html = "".join(
        f"<section><h2>{html.escape(label)}</h2><strong>{html.escape(value)}</strong></section>"
        for label, value in cards
    )
    rows = "".join(
        f"<tr><td>{html.escape(path)}</td><td>{row['requests']}</td>"
        f"<td>{_format(row['error_rate'], pct=True)}</td>"
        f"<td>{_format(row['latency_mean_ms'])}</td>"
        f"<td>{_format(row['latency_p95_ms'])}</td>"
        f"<td>{_format(row['cost_mean_usd'], cost=True)}</td></tr>"
        for path, row in report["by_path"].items()
    )
    recent = "".join(
        f"<tr><td>{html.escape(str(row['request_id'] or ''))}</td>"
        f"<td>{html.escape(str(row['path']))}</td><td>{row['status']}</td>"
        f"<td>{_format(row['latency_ms'])}</td>"
        f"<td>{_format(row['cost_usd'], cost=True)}</td><td>{row['total_tokens']}</td></tr>"
        for row in report["recent_requests"]
    )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI service - production signals</title>
<style>
body {{ font:16px system-ui; margin:2rem auto; padding:0 1rem; max-width:1100px; }}
.cards {{ display:flex; flex-wrap:wrap; gap:1rem; }}
section {{ border:1px solid #aaa; border-radius:8px; padding:1rem; }}
section h2 {{ font-size:1rem; }} strong {{ font-size:1.4rem; }}
.scroll {{ overflow-x:auto; }} table {{ border-collapse:collapse; width:100%; }}
th,td {{ padding:.6rem; border-bottom:1px solid #aaa; text-align:left; }}
footer {{ margin-top:2rem; }}
</style></head><body><h1>AI service - production signals</h1>
<p>Generated {html.escape(report['generated_at'])}</p>
<div class="cards">{card_html}</div>
<h2>By endpoint</h2><div class="scroll"><table><thead><tr>
<th>Path</th><th>Requests</th><th>Errors</th><th>Mean</th><th>p95</th><th>Cost / request</th>
</tr></thead><tbody>{rows}</tbody></table></div>
<h2>Last 60 requests</h2><div class="scroll"><table><thead><tr>
<th>Request ID</th><th>Path</th><th>Status</th><th>Latency</th><th>Cost</th><th>Tokens</th>
</tr></thead><tbody>{recent}</tbody></table></div>
<footer>Health probes are excluded. Costs are estimates of reported LLM usage;
embeddings, raw agent calls and unreported provider usage are not included.
No traffic means n/a, not a healthy system.</footer></body></html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log-file", default=None, help="Log file (default: stdin)")
    parser.add_argument("--html", default=None, help="Write a self-contained HTML dashboard")
    parser.add_argument("--json", default=None, help="Write the aggregates as JSON")
    args = parser.parse_args(argv)
    if args.log_file:
        lines = Path(args.log_file).read_text(encoding="utf-8").splitlines()
    else:
        lines = sys.stdin.read().splitlines()
    report = aggregate(parse_events(lines))
    print(render_terminal(report))
    for target, content in (
        (args.html, render_html(report)),
        (args.json, json.dumps(report, indent=2)),
    ):
        if target:
            output = Path(target)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(content, encoding="utf-8")
            print(f"saved -> {output}")
    return 0 if report["overall"]["requests"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
