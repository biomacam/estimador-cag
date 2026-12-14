from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app.sessions import MAX_TURNS


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file.

    ``../.env`` is the repo-root file shared with docker compose; a local
    ``.env`` inside ``ai-service/`` (if any) overrides it.
    """

    model_config = SettingsConfigDict(env_file=("../.env", ".env"), env_file_encoding="utf-8", extra="ignore")

    OPENAI_API_KEY: str | None = None
    ANTHROPIC_API_KEY: str | None = None
    APP_ENV: Literal["development", "staging", "production"] = "development"
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "DEBUG"

    # --- Session 3 fields (LiteLLM wrapper, Redis cache, Streamlit transport) ---
    PRIMARY_MODEL: str = "gpt-4o-mini"
    FALLBACK_MODEL: str = "claude-haiku-4-5-20251001"
    LLM_TIMEOUT: int = 30
    LLM_RETRIES: int = 2

    REDIS_URL: str = "redis://localhost:6379"
    CACHE_TTL: int = 86400

    # --- Semantic cache (composite key: deterministic bucket + vector similarity) ---
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    SEMANTIC_CACHE_THRESHOLD: float = 0.85
    SEMANTIC_CACHE_TTL: int = 86400
    # When True, the semantic cache LOGS potential hits but does NOT serve them.
    # Used to gather metrics before flipping the cache on in production.
    SEMANTIC_CACHE_LOG_ONLY: bool = False

    ESTIMATOR_API_BASE_URL: str = "http://localhost:8000"

    # --- Session attachments (local PDF/DOCX text extraction) ---
    MAX_ATTACHMENTS: int = 5
    MAX_ATTACHMENT_BYTES: int = 10 * 1024 * 1024
    # Per file, after extraction: bounds the tokens a single upload can add to the prompt.
    MAX_ATTACHMENT_CHARS: int = 60_000

    # --- Conversational sessions ---
    # user+assistant pairs kept in each session's history window.
    MAX_CONVERSATION_TURNS: int = Field(default=MAX_TURNS, ge=1)
    # Cheap model for the per-turn ProjectMetadata extraction (needs OPENAI_API_KEY).
    METADATA_EXTRACTOR_MODEL: str = "gpt-4o-mini"

    # --- History compression (cumulative summary + anchors) ---
    # "heuristic" (regex, no LLM call) or "llm" (one classifier call per evicted turn).
    ANCHOR_DETECTION_MODE: Literal["heuristic", "llm"] = "heuristic"
    # Cheap model for the cumulative summarizer and the LLM anchor classifier.
    COMPRESSION_MODEL: str = "gpt-4o-mini"

    # --- Actor-Critic-Boss ---
    # Read-only auditor of each draft; a cheap model is enough.
    CRITIC_MODEL: str = "gpt-4o-mini"
    # Each iteration = 1 actor + 1 critic call. Three = initial draft + two directed retries.
    BOSS_MAX_ITERATIONS: int = Field(default=3, ge=1, le=5)

    # --- Ingestion (Postgres persistence + data-source catalog + PII) ---
    DATABASE_URL: str = "postgresql+psycopg://estimator:estimator@localhost:5433/estimator"
    # Resolved relative to the working directory.
    CATALOG_PATH: Path = Path("data/catalog/catalog.yaml")
    # Root that ``CatalogSource.location`` entries are resolved against.
    INGESTION_DATA_ROOT: Path = Path("data/seed")
    # Must be a Spanish model: Presidio's default silently misses Hispanic names.
    PRESIDIO_SPACY_MODEL: str = "es_core_news_md"
    PSEUDONYM_FAKER_LOCALE: str = "es_ES"
    # HMAC salt behind pseudonym_mappings.original_hash; rotating it invalidates all mappings.
    PSEUDONYM_HASH_SALT: str = "change-me-in-prod"

    # --- RAG estimation (transcript -> grounded estimate) ---
    # Reformulation distills a transcript (small model); generation reasons over the
    # retrieved budgets (strongest model). Both go through LLMWrapper.
    REFORMULATION_MODEL: str = "gpt-5-mini"
    GENERATION_MODEL: str = "gpt-5"
    GENERATION_REASONING_EFFORT: Literal["minimal", "low", "medium", "high"] = "high"
    # Reasoning tokens count against this cap, so the 4000 wrapper default would
    # truncate the nested modules->tasks JSON. A cap, not a target.
    GENERATION_MAX_TOKENS: int = 64000
    RETRIEVAL_TOP_K: int = 10
    RETRIEVAL_DISTANCE_THRESHOLD: float = 0.6
    # Token budget for the assembled <source> block (tiktoken cl100k_base).
    MAX_CONTEXT_TOKENS: int = 16384
    IDEMPOTENCY_TTL: int = 86400
    # Independent keys (header X-API-Key) for the retrieval and estimate routers;
    # None disables the router (401 on every request).
    RETRIEVAL_API_KEY: str | None = None
    ESTIMATE_API_KEY: str | None = None

    # --- Hybrid search + cross-encoder reranking ---
    RETRIEVAL_SEARCH_MODE: Literal["vector", "hybrid"] = "vector"
    RERANKER_ENABLED: bool = True
    RERANKER_MODEL: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    # Candidates recalled before fusion/reranking, and the cut after reranking.
    RETRIEVAL_RECALL_TOP_K: int = Field(default=50, gt=0)
    RERANK_TOP_N: int = Field(default=5, gt=0)
    RRF_K: int = Field(default=60, gt=0)

    # --- Agentic estimator (manual Responses API loop) ---
    # The agent drives a MANUAL tool loop over the raw OpenAI Responses API — the one
    # deliberate exception to "everything goes through LLMWrapper". Plain defaults;
    # scripts/run_agent_s12.py overrides them per invocation via CLI flags.
    AGENT_MODEL: str = "gpt-5"
    AGENT_REASONING_EFFORT: Literal["minimal", "low", "medium", "high"] = "medium"
    # Safeguard on top of the natural stop (a turn with no more tool calls).
    # One iteration == one Responses API round-trip.
    AGENT_MAX_ITERATIONS: int = Field(default=10, ge=1)
    # Retrieval knobs the search_budgets tool passes to retrieve(). The agent issues
    # many narrow per-component queries, so it keeps fewer candidates per query.
    AGENT_SEARCH_TOP_K: int = Field(default=5, gt=0)
    AGENT_SEARCH_DISTANCE_THRESHOLD: float = 0.6

    # --- Per-task hours by vector search (app/rag/task_hours.py) ---
    # Neighbours per task search over the historical_task corpus.
    TASK_HOURS_TOP_K: int = Field(default=5, gt=0)
    # Cosine-distance floor: a task whose nearest historical task is farther than
    # this gets NO hours (has_match=False) instead of a low-confidence guess.
    TASK_HOURS_DISTANCE_THRESHOLD: float = 0.45
    # When the neighbours disagree beyond this coefficient of variation, emit an
    # hour RANGE with a reason instead of hiding the conflict in a point estimate.
    SYNTHESIS_ENABLED: bool = True
    SYNTHESIS_CONTRADICTION_THRESHOLD: float = Field(default=0.35, ge=0.0)

    # --- Estimation graph (app/graph, POST /v1/estimate/graph) ---
    # Extraction + classification are cheap structured calls. The consolidation
    # must reliably fill numeric fields (gpt-4o-mini tends to leave engineer_days
    # null), so it defaults to the stronger gpt-4o.
    GRAPH_EXTRACTION_MODEL: str = "gpt-4o-mini"
    GRAPH_GENERATION_MODEL: str = "gpt-4o"
    # search_budgets fan-out: one parallel branch per component (Send API). False keeps
    # the sequential loop (A/B baseline and rollback). The cap bounds concurrent
    # embedding calls + DB sessions so a wide transcript cannot hit provider rate limits.
    GRAPH_SEARCH_PARALLEL: bool = True
    GRAPH_SEARCH_MAX_CONCURRENCY: int = Field(default=4, ge=1)
    # Node resilience: transient failures (429/timeout/5xx/connection) are retried with
    # exponential backoff + jitter, then the node falls back (FALLBACK_MODEL, then a
    # deterministic estimate for generate_estimate). Timeouts are per node attempt.
    GRAPH_RETRY_MAX_ATTEMPTS: int = Field(default=3, ge=1)
    GRAPH_RETRY_INITIAL_INTERVAL_S: float = Field(default=0.5, ge=0.0)
    GRAPH_NODE_TIMEOUT_S: float = Field(default=120.0, gt=0)
    GRAPH_SEARCH_TIMEOUT_S: float = Field(default=30.0, gt=0)
    # In-process circuit breaker per dependency (llm:<provider>, retrieval).
    GRAPH_BREAKER_FAILURE_THRESHOLD: int = Field(default=5, ge=1)
    GRAPH_BREAKER_RESET_TIMEOUT_S: float = Field(default=30.0, gt=0)
    # Human-in-the-loop: when True a run that ends `needs_review` pauses at
    # `human_review` (interrupt) until POST /v1/estimate/graph/{id}/resume.
    GRAPH_HITL_ENABLED: bool = False
    # --- Session 14 supervisor (app/graph/supervisor) ---
    SUPERVISOR_ROUTER_MODEL: str = "gpt-4o-mini"
    SUPERVISOR_MAX_STEPS: int = Field(default=8, ge=1, le=32)
    SUPERVISOR_CONFIDENCE_THRESHOLD: float = Field(default=0.6, ge=0.0, le=1.0)
    SUPERVISOR_MIN_GROUNDED_RATIO: float = Field(default=0.5, ge=0.0, le=1.0)
    SUPERVISOR_PRIVILEGE_STRICT: bool = False
    SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS: int = Field(default=200, ge=0, le=5000)
    # Competition pattern: the estimate step runs a conservative and an aggressive
    # estimator in parallel plus a synthesizer that returns a range. Off by default.
    SUPERVISOR_COMPETITION_ENABLED: bool = False
    # Confidence penalty = SUPERVISOR_DIVERGENCE_PENALTY * divergence ratio (capped at 1).
    SUPERVISOR_DIVERGENCE_PENALTY: float = Field(default=0.4, ge=0.0, le=1.0)
    # Sandboxed persistence: queue an irreversible save_estimate after validation (which
    # forces the human gate to pause) and run persistence_agent under guard_action.
    SUPERVISOR_PERSISTENCE_ENABLED: bool = False
    # Shared secret for service-to-service calls (business backend -> AI service),
    # carried in the ``X-Service-Token`` header and checked by the middleware in
    # ``app/service_token.py`` on every route except /health and the docs. It is the
    # OUTER layer ("may you talk to me at all?"); RETRIEVAL_API_KEY / ESTIMATE_API_KEY
    # stay the inner one ("which endpoints may you use?").
    #
    # Empty/None deliberately DISABLES the check, unlike those keys (where an unset
    # key means 401 on everything): this knob sits in front of the whole app, so
    # defaulting it to "on" would break every test and every local uvicorn.
    # Deployments set it; local development and the test suite leave it blank.
    AI_SERVICE_TOKEN: str | None = None
    # Logfire service name for the traces. LOGFIRE_TOKEN (write token) can live in
    # .env or the process environment; without it spans run but nothing is
    # exported, so observability never breaks startup.
    LOGFIRE_SERVICE_NAME: str = "estimador-cag"
    LOGFIRE_TOKEN: str | None = None

    @model_validator(mode="after")
    def _salt_must_be_set_in_production(self) -> "Settings":
        if self.APP_ENV == "production" and self.PSEUDONYM_HASH_SALT == "change-me-in-prod":
            raise ValueError("PSEUDONYM_HASH_SALT must be changed from its default in production.")
        return self

    @property
    def is_llm_configured(self) -> bool:
        """True when at least one provider API key is set.

        Intentionally NOT enforced at startup: missing credentials must surface as a
        503 on the estimation endpoints, not as a crash before /health can respond.
        """
        return bool(self.OPENAI_API_KEY or self.ANTHROPIC_API_KEY)


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings (singleton)."""
    return Settings()
