from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings
from app.observability import begin_request, end_request
from app.embedding_pipeline.router import router as embeddings_router
from app.graph.observability import configure_logfire
from app.rag.rate_limiting import limiter, rate_limit_exceeded_handler
from app.routers import (
    estimate_graph,
    estimate_supervisor,
    estimations,
    ingestion,
    search,
    sessions,
)
from app.routers.rag_config import router as rag_config_router
from app.routers.rag_estimate import router as rag_estimate_router
from app.routers.rag_estimate_agent import router as rag_estimate_agent_router
from app.routers.rag_estimate_stages import router as rag_estimate_stages_router
from app.routers.rag_retrieval import router as rag_retrieval_router
from app.service_token import service_token_middleware
from app.services.llm_service import LLM_PROVIDER_ERROR_MESSAGE, LLMServiceError
from app.services.llm_wrapper import LLMConfigurationError


def configure_logging() -> None:
    """Set up structlog: JSON in production, human-readable in development."""
    settings = get_settings()

    if settings.APP_ENV == "production":
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer()

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application startup and shutdown lifecycle."""
    configure_logging()
    log = structlog.get_logger()
    settings = get_settings()
    if not settings.AI_SERVICE_TOKEN:
        # The AI service then accepts any caller that can reach it: fine on a
        # laptop, a misconfiguration anywhere else (compose requires the token).
        log.warning("service_token_disabled", hint="set AI_SERVICE_TOKEN to require X-Service-Token")
    # A broken catalog is a deploy-time problem: log it at startup, but keep /health reachable.
    try:
        from app.dependencies import get_catalog

        catalog = get_catalog()
        log.info(
            "catalog_loaded",
            version=catalog.version,
            sources_total=len(catalog.sources),
            sources_included=len(catalog.included_sources()),
        )
    except Exception as exc:  # noqa: BLE001
        log.error("catalog_load_failed", error_type=type(exc).__name__, error=str(exc)[:400])

    # Both graph variants share one Postgres checkpointer. Their thread IDs are
    # namespaced independently by their routers, so their states cannot collide.
    app.state.graph = None
    app.state.supervisor_graph = None
    async with AsyncExitStack() as graph_stack:
        try:
            from app.graph.checkpointer import open_checkpointer

            checkpointer = await graph_stack.enter_async_context(open_checkpointer())
        except Exception as exc:  # noqa: BLE001 — the graph is optional infrastructure.
            log.error(
                "graph_checkpointer_init_failed",
                error_type=type(exc).__name__,
                error=str(exc)[:400],
            )
        else:
            try:
                from app.graph.build import build_graph

                app.state.graph = build_graph(checkpointer)
                log.info("graph_ready")
            except Exception as exc:  # noqa: BLE001 — each graph is optional.
                log.error(
                    "graph_init_failed",
                    error_type=type(exc).__name__,
                    error=str(exc)[:400],
                )
            try:
                from app.graph.supervisor.build import build_supervisor_graph

                app.state.supervisor_graph = build_supervisor_graph(
                    checkpointer,
                    competitive=settings.SUPERVISOR_COMPETITION_ENABLED,
                    sandboxed=settings.SUPERVISOR_PERSISTENCE_ENABLED,
                )
                log.info("supervisor_graph_ready")
            except Exception as exc:  # noqa: BLE001 — each graph is optional.
                log.error(
                    "supervisor_graph_init_failed",
                    error_type=type(exc).__name__,
                    error=str(exc)[:400],
                )

        log.info("application_started", environment=settings.APP_ENV)
        yield
    log.info("application_shutdown")


app = FastAPI(
    title="Software Estimation CAG Service",
    description="AI-powered software estimation service using Cache Augmented Generation architecture",
    version="0.1.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.include_router(estimations.router)
app.include_router(sessions.router)
app.include_router(ingestion.router)
app.include_router(embeddings_router)
app.include_router(search.router)
# RAG: authenticated retrieval + grounded estimation, each with its own API key.
app.include_router(rag_retrieval_router)
app.include_router(rag_estimate_router)
app.include_router(rag_estimate_stages_router)
app.include_router(rag_estimate_agent_router)
app.include_router(estimate_graph.router)
app.include_router(estimate_supervisor.router)
app.include_router(rag_config_router)

# One span per graph node inside the request trace, plus FastAPI/httpx spans.
# No-op without LOGFIRE_TOKEN; never breaks startup (app/graph/observability.py).
configure_logfire(app)

# The @limiter decorators read ``app.state.limiter``; breaches become a JSON 429.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

# Shared-secret gate in front of the whole application. Starlette runs middleware
# in REVERSE registration order, so registering the token check before
# RequestMetricsMiddleware below yields
#
#     request_id  ->  service_token  ->  routers
#
# a correlation id is bound before a rejection is logged, and the 401
# short-circuits before any router or dependency runs. No-op while
# AI_SERVICE_TOKEN is unset (tests, local uvicorn); see app/service_token.py.
app.middleware("http")(service_token_middleware)


class RequestMetricsMiddleware:
    """Correlation and one metric event after the complete response, including SSE."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        request_id = request.headers.get("X-Request-ID") or str(uuid4())
        request.state.request_id = request_id
        bindings = structlog.contextvars.bind_contextvars(request_id=request_id)
        token = begin_request() if request.url.path not in {"/health", "/health/ready"} else None
        started = perf_counter()
        status = 500

        async def send_response(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_response)
        finally:
            try:
                if token is not None:
                    metrics = end_request(token)
                    structlog.get_logger().info(
                        "request_completed",
                        request_id=request_id,
                        path=request.url.path,
                        method=request.method,
                        status=status,
                        latency_ms=round((perf_counter() - started) * 1000, 3),
                        **metrics.as_dict(),
                    )
            finally:
                structlog.contextvars.reset_contextvars(**bindings)


app.add_middleware(RequestMetricsMiddleware)


@app.exception_handler(LLMConfigurationError)
async def llm_configuration_error_handler(
    request: Request, exc: LLMConfigurationError
) -> JSONResponse:
    """Translate a missing API key into a 503, whether raised in a route body or
    while resolving the ``get_llm_wrapper`` dependency (streaming endpoint)."""
    return JSONResponse(status_code=503, content={"detail": str(exc)})


@app.exception_handler(LLMServiceError)
async def llm_service_error_handler(request: Request, exc: LLMServiceError) -> JSONResponse:
    """The message stays generic; ``reason`` carries only a fixed code and, for validation
    failures, our own validator text (never provider exception text)."""
    return JSONResponse(
        status_code=502,
        content={"detail": LLM_PROVIDER_ERROR_MESSAGE, "reason": exc.reason.as_dict()},
    )


# Serves the static SSE demo page from app/static/, if present.
_STATIC_DIR = Path(__file__).resolve().parent / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=_STATIC_DIR), name="static")


@app.get("/health")
async def health_check(settings: Settings = Depends(get_settings)) -> dict:
    """Return service health status. Always 200 — never gated on LLM configuration,
    since this is the endpoint operators use to tell "missing secret" from "broken code"."""
    return {
        "status": "healthy",
        "version": "0.1.0",
        "environment": settings.APP_ENV,
        "llm_configured": settings.is_llm_configured,
    }
