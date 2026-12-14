# business-backend

Rails 8 frontend + business backend for `estimador-cag`. Consumes the FastAPI service in [`../ai-service/`](../ai-service/) (`../ai-service/app/`) for LLM estimations.

Organized by **contexts mirroring the Master's modules** — `estimation` (S04, transactional), `conversation` (S05, multi-turn + ACB) and `rag` (S07, Chunking Lab) — over an `EstimatorAi` foundation that is the only layer talking HTTP to the service. Full rules and layer map in [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Secciones de la UI

- **`/`** — home dashboard: un card por contexto del máster.
- **`/estimations`** — estimación transaccional (S04). Descripción de 20 a 2.000 caracteres (límite de `EstimationRequest` en `estimador-cag`).
- **`/chat_sessions`** — conversación multi-turno con adjuntos, tiers y modo Actor-Critic-Boss (S05). Transcripción de hasta 50.000 caracteres.
- **`/rag/chunking_comparisons`** — **Chunking Lab** (S07): comparativa de las 8 estrategias de chunking sobre el corpus de 17 presupuestos (`lib/estimator_ai/data/`), con estadísticas por estrategia (tokens, huérfanos/obesos, coste, segundos), barras de coste y playground de retrieval (top-k por similitud coseno, badges parent/child en `hierarchical`). Cada run se persiste (`chunking_comparisons`, payload JSONB) para revisitar resultados caros (contextual_retrieval ≈ $0.14 / 3 min) sin re-pagar. Las estrategias de pago son opt-in y van avisadas en el formulario; la llamada usa un timeout propio de 600 s.
- **`/rag/supervisor_estimation_runs`** — supervisor S14: inicio, bandeja de revisión, decisiones humanas, recuperación del checkpoint, enrutado y auditoría.
- **`/rag/estimation_runs`** — **RAG Wizard** (S09-S12): reformulación (`/v1/estimate/stages/reformulate`) → estructura propuesta por el agente (`/v1/estimate/agent/structure`, persona Neo) → revisión humana de módulos y tareas → horas por tarea con recuperación del agente (`/v1/estimate/agent/hours`, persona Trinity) → verificación de horas y tarifas. Cada etapa se puede re-ejecutar.
- **`/rag/index_runs`** — **Corpus / Índice**: ingesta asíncrona de una fuente del catálogo (`/api/v1/ingestion/runs`, con sondeo de `/jobs/{id}`) o indexación síncrona de presupuestos JSON (`/embeddings/ingest`, `chunk_type` `budget_component` o `historical_task`). El servicio no expone estadísticas del corpus, así que no se muestra el «antes/después».
- **`/rag/graph_estimation_runs`** — **Grafo** S13: inicio, estado desde el checkpoint y reanudación del único gate humano (`validation_review`) con días editados y comentario. Sin progreso en vivo, propuesta comercial ni PDF (el servicio no los ofrece).
- **`/agents/profiles`** y **`/agents/graph_flow`** — perfiles del agente hecho a mano (modelo, esfuerzo, iteraciones, búsqueda, persona y avatar vía Active Storage) y mapa de solo lectura del grafo S13 de este servicio.
- **`/ai_settings`** — **Ajustes**: modo de búsqueda (`vector`/`hybrid`) y reranking en caliente vía `/api/v1/config/retrieval`. Los modelos se fijan en el `.env` del servicio (no hay endpoint de modelos).

Para usar el supervisor, el RAG Wizard y el Grafo, configura el mismo `ESTIMATE_API_KEY` no vacío en el `.env` de la raíz: Docker Compose lo pasa tanto al servicio FastAPI como a Rails. Si el servicio IA tiene `AI_SERVICE_TOKEN`, Rails lo envía en `X-Service-Token` en cada petición (también desde la raíz). Para que el Grafo se pause en la revisión humana, activa además `GRAPH_HITL_ENABLED=true` en el `.env` de la raíz. Reinicia ambos servicios para cargarlo. No incluyas claves en Git. Después de actualizar el código ejecuta `docker compose exec business-backend bin/rails db:migrate` desde la raíz.

## Stack

- Ruby 3.4.4 / Rails 8.0.5
- PostgreSQL 16 (containerized)
- Tailwind CSS 4 via `tailwindcss-rails` (standalone binary, no Node required)
- Hotwire (Turbo + Stimulus) + Importmap + Propshaft
- Solid Cache / Queue / Cable — all in-memory in development, no Redis

## Quick start (Docker, recommended)

This service has no compose file of its own: it is orchestrated from the `estimador-cag` root together with the FastAPI service (`ai-service`) and the databases. All variables (database credentials, `AI_SERVICE_TOKEN`, `ESTIMATE_API_KEY`) come from the root `.env`, created from the root `.env.example`:

```bash
cd ..
cp .env.example .env   # then fill in the LLM key and change every `change-me`
docker compose up --build
```

App at http://localhost:3000 (the only published port). Healthcheck at `/up`. Rails calls the AI service at `http://ai-service:8000`, resolved by service name inside the compose network; that service publishes no port to the host.

The Rails database is the `postgres` service (internal; `localhost:5434` with the development override), separate from the AI service's pgvector `vector-db`.

The first build compiles native gems (`bootsnap`, `nokogiri`, `pg`, `debug`) and may take several minutes; subsequent builds are cached unless `Gemfile.lock` changes.

### Self-contained image

The [`Dockerfile`](Dockerfile) bakes in the gems, the application source and the compiled Tailwind stylesheet, and runs as the non-root user `rails`, so the image works without the source tree next to it. Its `ENTRYPOINT` ([`bin/docker-entrypoint`](bin/docker-entrypoint)) removes a stale PID file and runs `bin/rails db:prepare` (skip with `RUN_MIGRATIONS=false`) before starting the server (`bin/rails server -b 0.0.0.0 -p 3000`).

The root `docker-compose.yml` runs the image as built. For development, layer the override, which bind-mounts the source over `/rails` for hot reload, starts `bin/dev` (Puma + `tailwindcss:watch`) and runs as root because a non-root user cannot write to a bind mount coming from a Windows/macOS host:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build
```

The database is configured with discrete `DATABASE_*` variables, not a single `DATABASE_URL`: Rails applies `DATABASE_URL` to every environment, so `RAILS_ENV=test bin/rails test` would purge the development database.

The image keeps `RAILS_ENV=development` on purpose: Rails 8's `production:` block in `config/database.yml` needs four databases (primary, cache, queue, cable) plus a `SECRET_KEY_BASE`, which is out of scope here.

## Quick start (local, no Docker)

Requires Postgres listening on the local Unix socket.

```bash
bin/setup        # bundle install + db:prepare
bin/dev          # Puma + tailwindcss:watch via foreman, port 3000
```

`config/database.yml` reads `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_USER`, `DATABASE_PASSWORD` from ENV. When unset, Rails falls back to the Unix socket — that is the local-without-docker path.

## Common commands

```bash
# Run from the repo root
docker compose exec business-backend bin/rails console
docker compose exec business-backend bin/rails db:migrate
docker compose exec -e RAILS_ENV=test business-backend bin/rails test
docker compose exec business-backend bash

# Connect to the dev DB with psql
docker compose exec postgres psql -U postgres estimator_web_development

# Live logs
docker compose logs -f business-backend

# Add a gem (rebuild to bake it into the image)
docker compose exec business-backend bundle add <gem>
docker compose build business-backend
```

## Cross-service calls

Launched from the **monorepo root**, this service shares a network with the FastAPI `ai-service`. Rails reaches it at `http://ai-service:8000` (`ESTIMATOR_API_BASE_URL`, pinned by the compose file) and authenticates with `X-Service-Token` (`AI_SERVICE_TOKEN`). Outside that network the hostname does not resolve, by design.

## Production / Kamal

Out of scope. The `Dockerfile` here is development-only. The `kamal` and `thruster` gems and the `.kamal/` + `config/deploy.yml` files are leftovers from `rails new` and currently unused; they do not load at runtime (`require: false`) and can be removed if production stays off the table.
