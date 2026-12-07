# estimator-web

Rails 8 frontend + business backend for `estimador-cag`. Consumes the FastAPI service at the project root (`../app/`) for LLM estimations.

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

Para usar el supervisor, el RAG Wizard y el Grafo, configura el mismo `ESTIMATE_API_KEY` no vacío en el servicio FastAPI (archivo `.env` de la raíz) y en Rails (`estimator-web/.env`). Para que el Grafo se pause en la revisión humana, activa además `GRAPH_HITL_ENABLED=true` en el `.env` de la raíz. Reinicia ambos servicios para cargarlo. No incluyas claves en Git. Después de actualizar el código ejecuta `docker compose exec estimator-web bin/rails db:migrate` desde la raíz.

## Stack

- Ruby 3.4.4 / Rails 8.0.5
- PostgreSQL 16 (containerized)
- Tailwind CSS 4 via `tailwindcss-rails` (standalone binary, no Node required)
- Hotwire (Turbo + Stimulus) + Importmap + Propshaft
- Solid Cache / Queue / Cable — all in-memory in development, no Redis

## Quick start (Docker, recommended)

```bash
cp .env.example .env
docker compose up --build
```

App at http://localhost:3000. Healthcheck at `/up`.

To run it together with the FastAPI estimator (shared network, Rails calls `http://estimator:8000`), launch from the `estimador-cag` root instead:

```bash
cd ..
docker compose up --build
```

The Rails database service is `web-postgres` (host port **5433**), so it does not collide with the estimator's pgvector `postgres` (5432). Launching from the root and from this folder creates different Compose projects, so their named volumes are not shared.

The first build compiles native gems (`bootsnap`, `nokogiri`, `pg`, `debug`) and may take several minutes; subsequent builds are cached unless `Gemfile.lock` changes.

## Quick start (local, no Docker)

Requires Postgres listening on the local Unix socket.

```bash
bin/setup        # bundle install + db:prepare
bin/dev          # Puma + tailwindcss:watch via foreman, port 3000
```

`config/database.yml` reads `DATABASE_HOST`, `DATABASE_PORT`, `DATABASE_USER`, `DATABASE_PASSWORD` from ENV. When unset, Rails falls back to the Unix socket — that is the local-without-docker path.

## Common commands

```bash
docker compose exec estimator-web bin/rails console
docker compose exec estimator-web bin/rails db:migrate
docker compose exec estimator-web bin/rails test
docker compose exec estimator-web bash

# Connect to the dev DB with psql
docker compose exec web-postgres psql -U postgres estimator_web_development

# Live logs
docker compose logs -f estimator-web

# Add a gem (rebuild to bake it into the image)
docker compose exec estimator-web bundle add <gem>
docker compose build estimator-web
```

## Cross-service calls

When this project is launched from the **monorepo root** (`docker compose up` in `../`), it shares a network with the FastAPI estimator. Rails can reach it at `http://estimator:8000` (see `ESTIMATOR_API_BASE_URL` in `.env.example`). Launching `estimator-web` standalone leaves that hostname unresolvable — by design.

## Production / Kamal

Out of scope. The `Dockerfile` here is development-only. The `kamal` and `thruster` gems and the `.kamal/` + `config/deploy.yml` files are leftovers from `rails new` and currently unused; they do not load at runtime (`require: false`) and can be removed if production stays off the table.
