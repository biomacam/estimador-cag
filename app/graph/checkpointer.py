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
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy import make_url

from app.config import Settings, get_settings

log = structlog.get_logger()

# The AsyncPostgresSaver requires connections in this shape (what ``from_conn_string``
# used to set); the pool passes them to every connection it opens.
_CONNECTION_KWARGS = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
_POOL_MIN_SIZE = 1
_POOL_MAX_SIZE = 10


def saver_conninfo(settings: Settings | None = None) -> str:
    """Return a plain libpq DSN from ``DATABASE_URL`` (driver token stripped)."""
    url = make_url((settings or get_settings()).DATABASE_URL).set(
        drivername="postgresql"
    )
    return url.render_as_string(hide_password=False)


@asynccontextmanager
async def open_checkpointer() -> AsyncIterator[AsyncPostgresSaver]:
    """Open a pooled ``AsyncPostgresSaver`` over the project Postgres and set it up.

    A run paused at either the S13 gate (``GRAPH_HITL_ENABLED``) or the S14
    signal-based review gate can sit idle for hours or days; a single long-lived
    connection may be dropped by the server or a NAT in the meantime. The pool
    validates/reconnects on checkout, so a late resume always gets a live connection.
    ``setup()`` is idempotent (creates the tables on first run), so calling it on
    every startup is safe. The pool closes when the context exits.
    """
    pool = AsyncConnectionPool(
        conninfo=saver_conninfo(),
        min_size=_POOL_MIN_SIZE,
        max_size=_POOL_MAX_SIZE,
        kwargs=_CONNECTION_KWARGS,
        open=False,
    )
    await pool.open(wait=True)
    try:
        checkpointer = AsyncPostgresSaver(pool)
        await checkpointer.setup()
        log.info("graph_checkpointer_ready", pool_max=_POOL_MAX_SIZE)
        yield checkpointer
    finally:
        await pool.close()
