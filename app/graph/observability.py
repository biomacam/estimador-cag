"""Logfire observability for the graph.

``configure_logfire`` wires Pydantic Logfire once at startup:

* the per-node ``logfire.span("node: …")`` calls in ``nodes.py`` become one span
  per node inside the request trace;
* ``instrument_fastapi`` gives each HTTP request its root span;
* ``instrument_httpx`` captures the outbound OpenAI / embedding calls the nodes
  make (the OpenAI SDK uses httpx), so LLM latency shows up in the trace.

It is a **no-op without a token**: with ``send_to_logfire="if-token-present"`` a run
without a token still executes every span locally but exports nothing, so the
service never depends on Logfire being configured. The token comes from
``Settings.LOGFIRE_TOKEN`` (``.env``) or the ``LOGFIRE_TOKEN`` environment variable.
"""

from __future__ import annotations

import structlog

from app.config import get_settings

log = structlog.get_logger()

_configured = False


def configure_logfire(app=None) -> bool:
    """Configure Logfire once; ``True`` on success.

    Any failure (missing package, bad token, network) is logged and swallowed so
    observability never breaks startup. ``app`` is the FastAPI instance to
    instrument; ``None`` skips FastAPI instrumentation (e.g. a CLI run).
    """
    global _configured
    if _configured:
        return True
    try:
        import logfire

        settings = get_settings()
        logfire.configure(
            service_name=settings.LOGFIRE_SERVICE_NAME,
            # None falls back to the LOGFIRE_TOKEN environment variable.
            token=settings.LOGFIRE_TOKEN or None,
            send_to_logfire="if-token-present",
            console=False,
        )
        if app is not None:
            logfire.instrument_fastapi(app)
        logfire.instrument_httpx()
        _configured = True
        log.info("logfire_configured", service_name=settings.LOGFIRE_SERVICE_NAME)
        return True
    except Exception as exc:  # noqa: BLE001 — observability must never break startup.
        log.warning("logfire_configure_failed", error=str(exc)[:200])
        return False
