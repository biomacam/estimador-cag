---
name: docker-deploy-estimator
description: 'Use when building, running, or troubleshooting the estimator service via Docker/Docker Compose, editing the Dockerfile, or configuring environment variables for local/production runs. Triggers: "docker compose", "Dockerfile", "container", "deploy", "env vars".'
---

# Docker Deploy (estimator)

## When to Use
- Running the service locally via Docker Compose.
- Modifying the multi-stage `Dockerfile` or `docker-compose.yml`.
- Debugging container healthcheck or env var issues.

## Existing Setup
Repo layout: the AI service lives in `ai-service/` (Dockerfile, `pyproject.toml`, `app/`, `alembic/`, ...), the Rails client in `business-backend/`; `docker-compose.yml`, `.env.example` and `.env` are at the repo root.
- `ai-service/Dockerfile`: two-stage build (`builder` installs deps with `uv sync --no-install-project --no-dev`; `runtime` is a slim `python:3.14-slim` image running as non-root `appuser`). Self-contained: app, alembic, scripts, data and exercises are baked in. `docker-entrypoint.sh` runs `alembic upgrade head` (skip with `RUN_MIGRATIONS=false`) and then execs `CMD` (`uvicorn app.main:app --host 0.0.0.0 --port 8000`). Healthcheck hits `/health` via `urllib.request` (no curl in slim image).
- Root `docker-compose.yml` (strict, production-like): services `business-backend` (the ONLY one with `ports:`, 3000), `ai-service` (no `ports:` on purpose, internal only), `postgres` (Rails DB), `vector-db` (pgvector) and `redis`; `ai-service` loads the root `.env` via `env_file`. `docker-compose.dev.yml` is the development override (`docker compose -f docker-compose.yml -f docker-compose.dev.yml up`): publishes 8000/5432/5433/6379/8001, bind-mounts the source for hot reload, adds `--reload` and the Streamlit client.

## Procedure
1. Local run:
   ```bash
   cd estimator
   cp .env.example .env   # set OPENAI_API_KEY and/or ANTHROPIC_API_KEY
   docker compose up --build
   ```
   Service available at `http://localhost:8000` (docs at `/docs`).
2. Required env vars come from `app/config.py`'s `Settings`: at least one of `OPENAI_API_KEY`/`ANTHROPIC_API_KEY` (validated lazily, see below), `PRIMARY_MODEL`/`FALLBACK_MODEL`, `APP_ENV`, `LOG_LEVEL`. `get_settings()`/`get_llm_wrapper()` are only evaluated lazily where the LLM is actually invoked (never at import time in `main.py`), so a missing key does NOT crash the container at startup — `/health` always returns 200 with `llm_configured: false`, and `/api/v1/estimate*` returns a 503 naming the missing variable on first use. This is intentional: `/health` must stay reachable even when the LLM isn't configured yet, so an operator can tell "app is up, config is missing" apart from "app is crash-looping". Do not move `get_settings()`/`Settings()` construction to module import time or to `main.py` startup — that would reintroduce the crash-loop failure mode.
3. For production images: use the strict `docker-compose.yml` without the `docker-compose.dev.yml` override (no bind mounts, no `--reload`, no published ports except `business-backend`), keep the image's default `CMD`.
4. To add a new runtime dependency, add it to `pyproject.toml` `dependencies` — the builder stage re-runs `uv sync` only when `pyproject.toml`/`uv.lock` change (Docker layer caching).
5. Troubleshoot healthcheck failures with `docker compose logs ai-service` and confirm `/health` returns `{"status": "ok"}` (see `app/main.py`).

## Packaging: this is an application, not a library
`pyproject.toml` must declare `[tool.uv] package = false` and must NOT have a `[build-system]`/`uv_build` section. With `[build-system]` present and no `package = false`, `uv sync` tries to build and install the project itself as a package, which (with `uv_build`) expects a `src/<normalized_project_name>/__init__.py` layout — a folder unrelated to `app/`, the code that actually runs (`app/` is importable only because the working directory is on the path, not because it was installed). If `uv sync` ever fails during a build step demanding a `src/` layout, the fix is `package = false` plus deleting `[build-system]` and any `src/` folder — not creating the folder it's asking for.
