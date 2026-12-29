"""Per-request LLM usage shared with worker threads through a ContextVar."""

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from threading import Lock
from typing import Any


@dataclass
class RequestMetrics:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    _lock: Lock = field(default_factory=Lock, repr=False)

    def add(self, *, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
        with self._lock:
            self.llm_calls += 1
            self.prompt_tokens += tokens_in
            self.completion_tokens += tokens_out
            self.cost_usd += cost_usd

    def as_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "llm_calls": self.llm_calls,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "total_tokens": self.prompt_tokens + self.completion_tokens,
                "cost_usd": round(self.cost_usd, 6),
            }


# Worker threads inherit the object reference, not subsequent ContextVar rebindings.
_current: ContextVar[RequestMetrics | None] = ContextVar("request_metrics", default=None)


def begin_request() -> Token[RequestMetrics | None]:
    return _current.set(RequestMetrics())


def end_request(token: Token[RequestMetrics | None]) -> RequestMetrics:
    metrics = _current.get()
    _current.reset(token)
    if metrics is None:
        raise RuntimeError("No request metrics accumulator is active")
    return metrics


def record_llm_call(*, tokens_in: int, tokens_out: int, cost_usd: float) -> None:
    metrics = _current.get()
    if metrics is not None:
        metrics.add(tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost_usd)
