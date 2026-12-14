#!/bin/sh
# =============================================================================
# Entrypoint for the AI service
# =============================================================================
# Applies pending Alembic migrations, then execs whatever CMD was given.
#
# Migrations live here (and not in the compose ``command:``) so the image is
# deployable on its own: `docker run`, compose and a cloud runtime all arrive at
# a migrated schema before the server accepts traffic.
#
# ``exec "$@"`` matters: it replaces this shell with uvicorn so the server
# becomes PID 1 and receives SIGTERM directly. Without it, docker stop would
# hit the shell and the app would never shut down gracefully.
set -e

if [ "${RUN_MIGRATIONS:-true}" = "true" ]; then
    echo "[entrypoint] applying database migrations..."
    alembic upgrade head
    echo "[entrypoint] migrations up to date."
else
    echo "[entrypoint] RUN_MIGRATIONS=false — skipping alembic."
fi

exec "$@"
