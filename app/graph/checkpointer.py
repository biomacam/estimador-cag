"""Postgres checkpointer for the estimation graph.

The graph persists its state per ``thread_id`` in the SAME project Postgres that
holds the pgvector chunks: ``setup()`` creates the checkpointer's own tables
(``checkpoints``, ``checkpoint_writes``, ``checkpoint_blobs``,
``checkpoint_migrations``) next to them. No new infrastructure.

``AsyncPostgresSaver`` is built on async psycopg3 and wants a plain libpq DSN
(``postgresql://user:pass@host/db``), NOT the SQLAlchemy
``postgresql+psycopg://`` form of ``DATABASE_URL``; :func:`saver_conninfo`
derives it. On Windows, async psycopg cannot run on the default
``ProactorEventLoop`` — use a ``SelectorEventLoop`` (Docker/Linux is unaffected).
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy import make_url

from app.config import Settings, get_settings

log = structlog.get_logger()


def saver_conninfo(settings: Settings | None = None) -> str:
    """Return a plain libpq DSN from ``DATABASE_URL`` (driver token stripped)."""
    url = make_url((settings or get_settings()).DATABASE_URL).set(
        drivername="postgresql"
    )
    return url.render_as_string(hide_password=False)


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """Open an ``AsyncPostgresSaver`` over the project Postgres and set it up.

    ``setup()`` is idempotent (creates the tables on first run), so calling it on
    every startup is safe. The connection closes when the context exits.
    """
    async with AsyncPostgresSaver.from_conn_string(saver_conninfo()) as checkpointer:
        await checkpointer.setup()
        log.info("graph_checkpointer_ready")
        yield checkpointer
