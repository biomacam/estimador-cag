"""LiteLLM-backed wrapper that adds provider fallback, exact-match cache, cost tracking,
and structured logging to every LLM call in the estimator.

Design notes
------------
- The wrapper exposes two primitives: ``complete()`` (blocking, full response) and
  ``complete_stream()`` (yields chunks). Higher-level orchestration (preprocessing,
  validation, prompt building) stays in ``llm_service.py``.
- The Router is configured with two deployments under the same ``model_name``
  ("estimator") so LiteLLM can switch from primary to fallback transparently.
  When the caller overrides the model per-request (Session 2 live demos), we
  bypass the Router and call ``litellm.completion`` directly with explicit
  credentials — that path has no fallback by design.
- The cache key includes the full system prompt and the generation knobs, so any
  Session 2 toggle (preprocessing, num_examples, ACTIVE_OUTPUT_PROMPT) implicitly
  invalidates the cache without manual flushing.
"""

from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Iterator, TypeVar

import instructor
import litellm
import structlog
from litellm import Router
from pydantic import BaseModel

from app.observability import record_llm_call
from app.services.cache import EstimationCache
from app.services.evaluation import OK_FINISH_REASONS

log = structlog.get_logger()

StructuredResult = TypeVar("StructuredResult", bound=BaseModel)


class LLMTruncatedResponseError(Exception):
    """Raised when the provider stopped before completing the response."""


class LLMConfigurationError(Exception):
    """Raised when no LLM provider API key is configured."""


# Cost per 1M tokens (USD). Update as pricing changes.
MODEL_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-5": {"input": 1.25, "output": 10.00},
    "gpt-5-mini": {"input": 0.25, "output": 2.00},
    "claude-haiku-4-5": {"input": 1.00, "output": 5.00},
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
}


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    base = _normalise_model_name(model)
    costs = MODEL_COSTS.get(base) or MODEL_COSTS.get(model)
    if costs is None:
        candidates = [key for key in MODEL_COSTS if base.startswith(f"{key}-")]
        if candidates:
            costs = MODEL_COSTS[max(candidates, key=len)]
        else:
            log.warning("model_not_in_pricing_table", model=base)
            costs = {"input": 0.0, "output": 0.0}
    return round((tokens_in * costs["input"] + tokens_out * costs["output"]) / 1_000_000, 6)


def _normalise_model_name(model: str) -> str:
    """Strip provider prefixes like ``anthropic/`` that LiteLLM may emit."""
    return model.split("/", 1)[1] if "/" in model else model

#deduce el proveedor a partir del model name normalizado
def _provider_from_model(model: str) -> str:
    name = _normalise_model_name(model).lower()
    if name.startswith("claude"):
        return "anthropic"
    if name.startswith("gpt") or name.startswith("o1") or name.startswith("o3"):
        return "openai"
    return "unknown"


class LLMWrapper:
    """Unified LLM client with cache, fallback, and cost tracking."""

    def __init__(
        self,
        *,
        openai_api_key: str | None,
        anthropic_api_key: str | None,
        primary_model: str,
        fallback_model: str,
        timeout: int,
        num_retries: int,
        cache: EstimationCache,
    ):
        self.openai_api_key = openai_api_key
        self.anthropic_api_key = anthropic_api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout = timeout
        self.num_retries = num_retries
        self.cache = cache

        for model, field_name in ((primary_model, "primary_model"), (fallback_model, "fallback_model")):
            if self._api_key_for(model) is None:
                log.warning(
                    "llm_wrapper_missing_key_for_configured_model",
                    field=field_name,
                    model=model,
                    provider=_provider_from_model(model),
                )

        self.router = Router(
            model_list=[
                {
                    "model_name": "estimator",
                    "litellm_params": {
                        "model": primary_model,
                        # Keyed by what primary_model actually is, not by slot position,
                        # so PRIMARY_MODEL/FALLBACK_MODEL can be set to either provider.
                        "api_key": self._api_key_for(primary_model),
                        "timeout": timeout,
                    },
                },
                {
                    "model_name": "estimator",
                    "litellm_params": {
                        "model": fallback_model,
                        "api_key": self._api_key_for(fallback_model),
                        "timeout": timeout,
                    },
                },
            ],
            fallbacks=[{"estimator": ["estimator"]}],
            num_retries=num_retries,
        )

    def _api_key_for(self, model: str) -> str | None:
        """Resolve the key by what the model string actually is, matching ``_dispatch``'s
        per-request override path instead of assuming primary=OpenAI, fallback=Anthropic."""
        return self.anthropic_api_key if _provider_from_model(model) == "anthropic" else self.openai_api_key

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def complete_structured(
        self,
        *,
        system_prompt: str,
        user_message: str,
        response_model: type[StructuredResult],
        model_override: str | None = None,
        max_tokens: int = 4000,
        max_retries: int = 6,
        reasoning_effort: str | None = None,
    ) -> tuple[StructuredResult, dict[str, Any]]:
        """Generate and cache only validated structured responses via Instructor.

        Uses the primary model directly, without the legacy Router's fallback.
        ``reasoning_effort`` is forwarded to reasoning models (gpt-5 family).
        """
        target_model = model_override or self.primary_model
        provider = _provider_from_model(target_model)
        mode = instructor.Mode.TOOLS if provider == "anthropic" else instructor.Mode.JSON_SCHEMA
        schema = json.dumps(response_model.model_json_schema(), sort_keys=True)
        schema_digest = hashlib.sha256(schema.encode("utf-8")).hexdigest()
        prompt_key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=target_model,
            max_tokens=max_tokens,
            thinking_budget=None,
        )
        cache_digest = hashlib.sha256(
            f"{mode.value}:{schema_digest}:{prompt_key}".encode("utf-8")
            if reasoning_effort is None
            else f"{mode.value}:{schema_digest}:{prompt_key}:{reasoning_effort}".encode("utf-8")
        ).hexdigest()
        cache_key = f"structured:{cache_digest}"
        cached = self.cache.get(cache_key)
        if cached is not None:
            # A replay spends nothing, whatever the original call cost.
            return response_model.model_validate(cached["result"]), {
                **cached["meta"], "tokens_in": 0, "tokens_out": 0, "cost_usd": 0.0, "cache_hit": True,
            }

        validated, meta = self._structured_call(
            target_model=target_model,
            mode=mode,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            response_model=response_model,
            max_tokens=max_tokens,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
            event="llm_structured_call",
        )
        self.cache.set(cache_key, {"result": validated.model_dump(mode="json"), "meta": meta})
        return validated, {**meta, "cache_hit": False}

    def complete_structured_chat(
        self,
        *,
        messages: list[dict[str, str]],
        response_model: type[StructuredResult],
        model_override: str | None = None,
        max_tokens: int = 4000,
        max_retries: int = 6,
    ) -> tuple[StructuredResult, dict[str, Any]]:
        """``complete_structured`` for a ready-made ``messages`` list (system + history + user).

        Never cached: a key would have to cover the whole history, and every turn differs.
        """
        target_model = model_override or self.primary_model
        provider = _provider_from_model(target_model)
        mode = instructor.Mode.TOOLS if provider == "anthropic" else instructor.Mode.JSON_SCHEMA
        validated, meta = self._structured_call(
            target_model=target_model,
            mode=mode,
            messages=messages,
            response_model=response_model,
            max_tokens=max_tokens,
            max_retries=max_retries,
            event="llm_structured_chat",
        )
        return validated, {**meta, "cache_hit": False}

    def _structured_call(
        self,
        *,
        target_model: str,
        mode: instructor.Mode,
        messages: list[dict[str, str]],
        response_model: type[StructuredResult],
        max_tokens: int,
        max_retries: int,
        event: str,
        reasoning_effort: str | None = None,
    ) -> tuple[StructuredResult, dict[str, Any]]:
        """Instructor call returning the validated model plus model, provider, latency, tokens
        and cost. Instructor folds the usage of its re-prompts into the returned completion."""
        client = instructor.from_litellm(litellm.completion, mode=mode)
        log.info(
            f"{event}_started",
            model=target_model,
            response_model=response_model.__name__,
            mode=mode.value,
            messages=len(messages),
        )
        started = time.perf_counter()
        # Only sent when set: LiteLLM forwards it to reasoning models and translates
        # max_tokens to max_completion_tokens.
        extra: dict[str, Any] = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
        result, completion = client.chat.completions.create_with_completion(
            model=target_model,
            api_key=self._api_key_for(target_model),
            timeout=self.timeout,
            messages=messages,
            response_model=response_model,
            max_tokens=max_tokens,
            max_retries=max_retries,
            **extra,
        )
        validated = response_model.model_validate(result.model_dump())
        usage = getattr(completion, "usage", None)
        tokens_in = getattr(usage, "prompt_tokens", 0) or 0
        tokens_out = getattr(usage, "completion_tokens", 0) or 0
        model = _normalise_model_name(getattr(completion, "model", None) or target_model)
        cost_usd = _estimate_cost(model, tokens_in, tokens_out)
        record_llm_call(tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=cost_usd)
        meta = {
            "model": model,
            "provider": _provider_from_model(model),
            "latency_ms": int((time.perf_counter() - started) * 1000),
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "cost_usd": cost_usd,
        }
        log.info(f"{event}_completed", response_model=response_model.__name__, **meta)
        return validated, meta

    def complete(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
        thinking_budget: int | None = None,
    ) -> dict[str, Any]:
        """Single LLM call with cache + (optional) fallback. Returns the legacy dict shape
        plus ``cache_hit`` and ``cost_usd`` fields. Raises ``LLMTruncatedResponseError``
        (without caching) if the provider stops before a full response.
        """
        cache_key_model = model_override or self.primary_model
        cache_key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=cache_key_model,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
        )
        cached = self.cache.get(cache_key)
        if cached:
            return {**cached, "cache_hit": True}

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=thinking_budget,
            model_override=model_override,
        )

        log.info(
            "llm_call_started",
            mode="blocking",
            model=model_override or self.primary_model,
            has_thinking=thinking_budget is not None,
        )
        t0 = time.perf_counter()
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            log.error(
                "llm_call_failed",
                error_type=type(exc).__name__,
                error=str(exc),
                latency_ms=latency_ms,
            )
            raise

        latency_ms = int((time.perf_counter() - t0) * 1000)
        result = self._normalise_response(response, latency_ms=latency_ms)
        record_llm_call(
            tokens_in=result["usage"]["input_tokens"],
            tokens_out=result["usage"]["output_tokens"],
            cost_usd=result["cost_usd"],
        )

        if result["finish_reason"] not in OK_FINISH_REASONS:
            log.error(
                "llm_response_truncated",
                model=result["model"],
                provider=result["provider"],
                finish_reason=result["finish_reason"],
                latency_ms=latency_ms,
            )
            raise LLMTruncatedResponseError(
                f"Provider stopped before completing the response (finish_reason={result['finish_reason']!r})"
            )

        log.info(
            "llm_call_completed",
            model=result["model"],
            provider=result["provider"],
            input_tokens=result["usage"]["input_tokens"],
            output_tokens=result["usage"]["output_tokens"],
            cost_usd=result["cost_usd"],
            latency_ms=latency_ms,
            finish_reason=result["finish_reason"],
        )
        self.cache.set(cache_key, result)
        return {**result, "cache_hit": False}

    def complete_stream(
        self,
        *,
        system_prompt: str,
        user_message: str,
        model_override: str | None = None,
        max_tokens: int = 4000,
    ) -> Iterator[str]:
        """Yield text chunks as they arrive from the model.

        Cache hits replay the cached estimation as a single chunk so the client UX
        stays consistent. Cache misses stream live; once the stream ends, a
        non-``stop``/``end_turn`` finish reason raises ``LLMTruncatedResponseError``
        instead of caching — only complete responses are ever cached (no ``cost_usd``
        either way when the provider omits streaming usage; that gap is logged).
        """
        cache_key_model = model_override or self.primary_model
        cache_key = EstimationCache.make_key(
            system_prompt=system_prompt,
            user_message=user_message,
            model=cache_key_model,
            max_tokens=max_tokens,
            thinking_budget=None,
        )
        cached = self.cache.get(cache_key)
        if cached:
            log.info("stream_cache_hit", chars=len(cached.get("estimation", "")))
            yield cached.get("estimation", "")
            return

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        kwargs = self._build_call_kwargs(
            messages=messages,
            max_tokens=max_tokens,
            thinking_budget=None,
            model_override=model_override,
            stream=True,
        )

        log.info(
            "llm_stream_started",
            model=model_override or self.primary_model,
        )
        t0 = time.perf_counter()
        full_text: list[str] = []
        finish_reason: str | None = None
        usage = None
        served_model = model_override or self.primary_model
        try:
            response = self._dispatch(model_override=model_override, **kwargs)
            for chunk in response:
                served_model = getattr(chunk, "model", None) or served_model
                usage = getattr(chunk, "usage", None) or usage
                delta = _extract_delta(chunk)
                if delta:
                    full_text.append(delta)
                    yield delta
                chunk_finish_reason = _extract_finish_reason(chunk)
                if chunk_finish_reason:
                    finish_reason = chunk_finish_reason
        except Exception as exc:
            latency_ms = int((time.perf_counter() - t0) * 1000)
            log.error(
                "llm_stream_failed",
                error_type=type(exc).__name__,
                error=str(exc),
                latency_ms=latency_ms,
            )
            raise
        finally:
            if usage is None:
                log.warning("llm_stream_usage_missing", model=served_model)
            tokens_in = getattr(usage, "prompt_tokens", 0) or 0
            tokens_out = getattr(usage, "completion_tokens", 0) or 0
            record_llm_call(
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost_usd=_estimate_cost(served_model, tokens_in, tokens_out),
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        rendered = "".join(full_text)
        normalised_finish_reason = finish_reason.lower() if finish_reason else None

        if normalised_finish_reason not in OK_FINISH_REASONS:
            # Tokens already reached the client — this only stops the cache from
            # replaying an incomplete estimation on the next identical request.
            log.error(
                "llm_stream_truncated",
                finish_reason=normalised_finish_reason,
                latency_ms=latency_ms,
                chars=len(rendered),
            )
            raise LLMTruncatedResponseError(
                f"Provider stopped before completing the response (finish_reason={normalised_finish_reason!r})"
            )

        log.info("llm_stream_completed", latency_ms=latency_ms, chars=len(rendered))

        self.cache.set(
            cache_key,
            {
                "estimation": rendered,
                "model": model_override or self.primary_model,
                "provider": _provider_from_model(model_override or self.primary_model),
                "finish_reason": normalised_finish_reason,
                "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "latency_ms": latency_ms,
                "cost_usd": 0.0,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_call_kwargs(
        self,
        *,
        messages: list[dict],
        max_tokens: int,
        thinking_budget: int | None,
        model_override: str | None,
        stream: bool = False,
    ) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
        }
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}

        if thinking_budget is not None:
            target_model = model_override or self.primary_model
            if _provider_from_model(target_model) == "anthropic":
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": thinking_budget}
                kwargs["max_tokens"] = max(max_tokens, thinking_budget + 1024)
            else:
                log.warning(
                    "thinking_budget_ignored_for_provider",
                    provider=_provider_from_model(target_model),
                    model=target_model,
                )
        return kwargs

    def _dispatch(self, *, model_override: str | None, **kwargs: Any) -> Any:
        """Call the Router (with fallback) or LiteLLM directly when the caller
        wants a specific model."""
        if model_override:
            api_key = (
                self.anthropic_api_key
                if _provider_from_model(model_override) == "anthropic"
                else self.openai_api_key
            )
            return litellm.completion(
                model=model_override,
                api_key=api_key,
                timeout=self.timeout,
                num_retries=self.num_retries,
                **kwargs,
            )
        return self.router.completion(model="estimator", **kwargs)

    @staticmethod
    def _normalise_response(response: Any, *, latency_ms: int) -> dict[str, Any]:
        choice = response.choices[0]
        finish_reason = (choice.finish_reason or "stop").lower()
        usage = response.usage
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        total_tokens = getattr(usage, "total_tokens", input_tokens + output_tokens) or (
            input_tokens + output_tokens
        )

        model = _normalise_model_name(response.model)
        return {
            "estimation": choice.message.content or "",
            "model": model,
            "provider": _provider_from_model(model),
            "finish_reason": finish_reason,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
            },
            "latency_ms": latency_ms,
            "cost_usd": _estimate_cost(model, input_tokens, output_tokens),
        }


def _extract_delta(chunk: Any) -> str:
    """Pull the text delta out of a LiteLLM streaming chunk."""
    try:
        delta = chunk.choices[0].delta
    except (AttributeError, IndexError):
        return ""
    content = getattr(delta, "content", None)
    return content or ""


def _extract_finish_reason(chunk: Any) -> str | None:
    """Pull the finish reason out of a LiteLLM streaming chunk, if this one carries it."""
    try:
        return chunk.choices[0].finish_reason
    except (AttributeError, IndexError):
        return None
