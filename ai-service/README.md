# ai-service — Servicio IA (FastAPI)

Servicio FastAPI de `estimador-cag`: estimación, ingesta, embeddings, recuperación (RAG), agente, grafo LangGraph y supervisor. Es autocontenido: código (`app/`), migraciones (`alembic/`), datos de ejemplo (`data/`), scripts, tests, dependencias (`pyproject.toml` + `uv.lock`) y `Dockerfile` viven en esta carpeta.

Para arrancar todo el sistema con Docker Compose (servicio IA + Rails + bases de datos), consulta el [README de la raíz](../README.md). Los comandos de este documento (`uv run ...`, `scripts/...`, `evals/...`, `tests/...`) se ejecutan **desde `ai-service/`**, salvo los `docker compose ...`, que se lanzan desde la raíz del repo.

Configuración: `app/config.py` lee `../.env` (el `.env` de la raíz, el mismo que usa Docker Compose) y, si existe, un `ai-service/.env` que lo sobrescribe.

Autenticación entre servicios: si `AI_SERVICE_TOKEN` tiene valor, un middleware ([`app/service_token.py`](app/service_token.py)) exige la cabecera `X-Service-Token` en todas las rutas salvo `/health` y `/docs`. Es la capa exterior («¿eres un servicio autorizado?»); `RETRIEVAL_API_KEY` / `ESTIMATE_API_KEY` (`X-API-Key`) siguen siendo la interior («¿qué endpoints puedes usar?»), y tener el token no abre los routers con clave. Vacío desactiva la comprobación (tests y `uv run uvicorn` en local; el servicio lo avisa al arrancar con `service_token_disabled`), pero Docker Compose exige el token y no arranca sin él. Los scripts, `evals/` y `streamlit_app.py` envían el token automáticamente si está configurado.

## Evaluación del servicio desplegado

Guía breve de ejecución e interpretación: [evaluación y dashboard](../docs/evaluation.md).

[`eval/run_eval.py`](eval/run_eval.py) ejecuta [`eval/golden_set.json`](eval/golden_set.json)
contra `POST /v1/estimate/from-transcript` del servicio real, sin mocks ni claves
de idempotencia. Consume llamadas de pago: se ejecuta deliberadamente, no como
parte de los tests ordinarios. El servicio debe estar accesible desde el entorno
en el que se ejecuta el harness.

Desde `ai-service/`, con `AI_SERVICE_TOKEN` y `ESTIMATE_API_KEY` exportados en el
entorno (no se cargan automáticamente desde `.env`):

```powershell
uv run python eval\run_eval.py --base-url http://localhost:8000
uv run python eval\run_eval.py --base-url http://localhost:8000 --limit 1
```

`EVAL_BASE_URL` permite configurar la URL por entorno; `--case ID` selecciona un
caso y `--out DIRECTORIO` cambia el destino de los informes.

Cada ejecución imprime el resumen y guarda un JSON nuevo en `eval/reports/`,
con fecha UTC y microsegundos en el nombre, sin sobrescribir informes anteriores.
El informe conserva `started_at`, `finished_at`, `base_url`, `endpoint`, `cases`
y las métricas agregadas bajo `metrics`:

| Métrica | Interpretación |
|---|---|
| `within_range_rate` | Fracción de estimaciones evaluadas dentro del rango, con extremos incluidos. |
| `mean_absolute_error` | Media del error absoluto frente a `expected_engineer_days`, en jornadas de ingeniería, no puntos. |
| `abstention_correct` | Todos los casos de abstención evaluados respondieron sin estimación. |
| `mean_latency_ms` | Latencia media de todas las peticiones, incluidas las fallidas. |

También se registran p95 de latencia, inclusión de fuentes, validez de citas y
recuentos de casos. Sin observaciones para una métrica se guarda `null` y se
imprime `n/a`, no un cero ni una señal de seguridad positiva. Los errores HTTP o
de transporte se conservan como casos fallidos de tipo `error`: cuentan en la
latencia y el total, pero no en las métricas de estimaciones o abstenciones
evaluadas. El código de salida es 0 solo si pasan todos los casos.

Los valores esperados y rangos del golden set siguen siendo referencias
manuales pendientes de validación; producir métricas no valida su fundamento.

## Dashboard de producción

El middleware de [`app/main.py`](app/main.py) emite un evento estructurado
`request_completed` por petición, con `request_id`, `path`, `method`, `status`,
`latency_ms`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `llm_calls`
y `cost_usd`. Incluye los rechazos previos al router y espera al final de las
respuestas en streaming. `/health` y `/health/ready` quedan excluidos para que las
sondas no dominen las métricas. `/health` sigue comprobando solo configuración:
no llama al modelo.

[`app/observability.py`](app/observability.py) acumula las llamadas del
[`LLMWrapper`](app/services/llm_wrapper.py) por petición, también desde threads.
El coste estimado usa tokens de entrada/salida y las tarifas por millón de
`MODEL_COSTS`, con el modelo servido, incluidos snapshots. Las tarifas requieren
mantenimiento; no son facturación del proveedor. Los replays de caché no suman
llamadas ni coste. Un modelo sin tarifa genera `model_not_in_pricing_table`; un
stream sin uso declarado genera `llm_stream_usage_missing`. En esos casos el
coste puede estar infravalorado. Tampoco se incluyen embeddings, llamadas del
agente que omiten el wrapper ni intentos fallidos sin uso devuelto.

[`eval/dashboard.py`](eval/dashboard.py) lee los logs JSON de producción
(`APP_ENV=production`) y muestra media/p95 de latencia, coste medio por petición
y tasa de respuestas **distintas de 200**, globales y por endpoint. El HTML
autocontenido también muestra las últimas 60 peticiones con coste y latencia.
Es una instantánea del tráfico registrado, no una evaluación de calidad del
modelo; se puede regenerar periódicamente sin llamar a ningún proveedor.

Desde la raíz del repositorio, captura los logs de Compose:

```powershell
New-Item -ItemType Directory -Force ai-service\eval\reports | Out-Null
docker compose logs --no-color --no-log-prefix ai-service |
    Set-Content -Encoding UTF8 ai-service\eval\reports\production.log
```

Después, desde `ai-service/`:

```powershell
uv run python eval\dashboard.py --log-file eval\reports\production.log `
    --html eval\reports\dashboard.html --json eval\reports\dashboard.json
```

Sin `--log-file` lee stdin. Los paneles se guardan como snapshots regenerables;
los informes de evaluación conservan sus nombres únicos. Si no hay eventos se
indica `n/a` y el comando devuelve 1, nunca una tasa de error de cero engañosa.
Los logs ajenos al evento se ignoran; métricas inválidas se rechazan
explícitamente. Logfire sigue disponible para las trazas ya instrumentadas;
este dashboard no requiere credenciales ni un servicio externo.

## Esquema de persistencia

La migración `0002_document_chunks` amplía la migración de ingesta existente (`0001`) con `documents` y `chunks`.

- **Dos tablas:** un documento puede producir muchos chunks. Separarlos evita duplicar la metadata del documento y conserva la integridad referencial; `ON DELETE CASCADE` elimina sus chunks al borrar el documento.
- **Metadata JSONB:** los atributos estables, como tipo de documento o tipo de chunk, son columnas tipadas; los atributos variables, como tags, scope o tecnologías, quedan en JSONB. El índice GIN de `chunks.metadata` permite consultarlos sin migrar el esquema por cada clave nueva. En el ORM el atributo se llama `metadata_json` porque `metadata` está reservado por SQLAlchemy; el nombre SQL sigue siendo `metadata`.
- **`vector(1536)` nullable:** 1536 es la dimensión de `text-embedding-3-small`; cambiarla exige volver a generar los embeddings. `NULL` deja abierta una futura ingesta asíncrona en dos etapas, aunque el flujo actual guarda chunk y embedding en la misma transacción.
- **Distancia cosine:** usamos `cosine_distance` (`<=>`), la convención más extendida en RAG. Para embeddings normalizados, cosine, inner product y L2 producen rankings equivalentes; la elección es semántica y operativa, no una mejora de precisión. Además, `<=>` coincide con la operator class `vector_cosine_ops` prevista para un futuro índice HNSW, evitando que PostgreSQL ignore el índice por incompatibilidad de operador.
- **Sin índice vectorial por ahora:** el corpus de ejemplo tiene cientos de chunks, donde un sequential scan exacto es suficiente y evita el espacio y mantenimiento extra de un índice. Mediremos el corpus y la latencia antes de añadir HNSW y ajustar sus parámetros.

### English full-text search

Migration `0006_chunks_fts_english` replaces the Spanish configuration from
`0005_chunks_fts_spanish` with `english` to match the budget corpus.
The `chunks.content_tsv` column is a
`GENERATED ALWAYS ... STORED` `tsvector` computed from `content`, with the GIN
index `ix_chunks_content_tsv`. PostgreSQL recomputes it on content inserts and
updates; lexical queries use `plainto_tsquery('english', ...)` for matching English
stemming and stop words.

Compose applies the migration through `alembic upgrade head` when the API starts.
It rebuilds the generated column and index for existing rows, preserving chunk
data and embeddings. This takes an exclusive table lock during the migration;
allow for a maintenance window on large datasets. Downgrade restores the Spanish
column and index and should be paired with the previous application version.

### Hybrid retrieval and RRF

`app.rag.retrieval.pipeline.retrieve()` returns one unique best-first chunk ranking.
Hybrid mode retrieves up to `RETRIEVAL_RECALL_TOP_K` candidates from each branch:
cosine-distance vector search and English keyword search using `content_tsv @@
plainto_tsquery('english', query_text)`, ordered by `ts_rank_cd` descending.
Both branches apply the same sector, year and chunk-type filters; the distance
threshold applies only to the vector branch.

Reciprocal Rank Fusion sums `1 / (RRF_K + rank)` for each chunk across the two
rankings, with positions starting at 1. `RRF_K` is a positive environment setting
(default 60). Scores are not mixed directly; shared chunks appear only once.
Branch ties and fused-score ties break by ascending chunk id for reproducibility.
Without reranking, the fused list is cut to `top_k`; with reranking, the first
`RETRIEVAL_RECALL_TOP_K` fused candidates are rescored and cut to `RERANK_TOP_N`.
Lexical-only chunks retain the existing display distance sentinel `1.0`; this is
not a measured cosine distance and is not used by RRF or the reranker.

Both `POST /v1/retrieval/search` (retrieval API key) and
`POST /v1/estimate/stages/retrieve` (estimate API key) accept explicit switches:

| Configuration | `search_mode` | `rerank` |
|---|---|---|
| A: vector baseline | `"vector"` | `false` |
| B: hybrid RRF | `"hybrid"` | `false` |
| C: vector + reranking | `"vector"` | `true` |
| D: hybrid RRF + reranking | `"hybrid"` | `true` |

Send both switches to avoid runtime defaults affecting an experiment. For example:

```powershell
$headers = @{ "X-API-Key" = "<your-retrieval-api-key>" }
$body = @{
    query_text = "presupuestos de desarrollo de comercio electrónico"
    search_mode = "hybrid"
    rerank = $false
    top_k = 5
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/retrieval/search" `
    -Method Post -Headers $headers -ContentType "application/json" -Body $body
```

When omitted, switches resolve from the Redis runtime override and then settings.
The stage endpoint now uses the same pipeline and precedence as the search
endpoint; send `"search_mode": "vector", "rerank": false` for its old vector-only
behavior. The legacy `POST /search` remains vector-only.

`uv run python scripts/eval_retrieval_s10.py` runs all four configurations through
the shared pipeline. It requires the migrated PostgreSQL database, an ingested
corpus, an embedding-provider key and available cross-encoder weights; model
downloads happen on first use. All runs use the same `RRF_K` and recall limit.

### Cross-encoder: recall 50, rerank 5

The shared retrieval pipeline resolves the lazy `CrossEncoderReranker` only when
reranking is enabled and candidates exist. It scores up to 50 `(query, content)`
pairs in a worker thread, then keeps the five highest-scoring chunks. For hybrid
search, RRF first merges both recall lists; only the first 50 fused candidates
reach the cross-encoder. Tied scores retain the recall order.

Defaults in `.env`:

```dotenv
RETRIEVAL_RECALL_TOP_K=50
RERANK_TOP_N=5
RERANKER_ENABLED=true
```

Set `"rerank": true` or `"rerank": false` in either retrieval endpoint to override
the toggle for one request. To change subsequent retrievals without editing code
or restarting the API, update the Redis-backed runtime toggle:

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/config/retrieval" `
    -Method Put -ContentType "application/json" -Body '{"rerank":false}'
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/config/retrieval" `
    -Method Put -ContentType "application/json" -Body '{"rerank":true}'
```

Explicit request switches take precedence. `{"rerank":null}` clears the runtime
override and restores the environment default. The full transcript pipeline also
reads this toggle, except when replaying a cached idempotent result.

Disabled reranking does not load or run the cross-encoder and returns `top_k`
chunks in recall order. Enabled reranking returns up to `RERANK_TOP_N`, or fewer
when recall finds fewer candidates. First use may download model weights; model
loading/inference failures raise a retrieval error (HTTP 502), never silently
fall back to the original ranking. Invalid score counts or non-finite scores are
rejected explicitly.

### Golden set and measured comparison

`evals/golden_retrieval.json` contains five manually reviewed project descriptions
and relevant budget ids, annotated by requested functionality rather than sector
alone. `scripts/eval_retrieval_s10.py` evaluates A/B/C/D with real embeddings and
cross-encoder inference. It saves the comparison in `evals/retrieval_results.md`
and individual measured rankings, latencies, settings and corpus fingerprints in
`evals/retrieval_results.json`.

Run against a dedicated PostgreSQL database with migrations applied and all 15
base budgets ingested (52 budget-component chunks). The evaluator rejects missing,
unembedded or additional budget-component chunks rather than publishing a
misleading comparison:

```powershell
uv run python scripts/eval_retrieval_s10.py --output evals/retrieval_results.json
```

Precision@5 is relevant retrieved chunks divided by five, averaged over the five
queries. A chunk inherits its parent's manually annotated relevance; different
chunks from the same budget count separately. Q2/Q3/Q4 have fewer than five
relevant chunks, which limits their maximum scores. Each query/configuration has
one discarded warm-up and three measured runs. Latency includes retrieval and
reranking but excludes query embedding, initial model loading and HTTP overhead.
The shipped dataset, queries and current full-text configuration are English.
Lexical match counts are recorded to diagnose restrictive keyword matching.
`evals/retrieval_results.json` and `.md` contain measurements rerun with English
full-text search after migration `0006`, using an isolated database, real
embeddings and the locally cached cross-encoder. The lexical branch still finds
no matches for these long project descriptions because `plainto_tsquery` requires
all non-stop-word terms to occur in a single chunk.

### Two-phase estimation agent

Two endpoints (estimate API key, 15 requests/minute per key) drive the
hand-written agent in two reviewable phases. The composition lives in
`app/services/agent_estimation.py`:

| Endpoint | Phase | Response |
|---|---|---|
| `POST /v1/estimate/agent/structure` | The agent decomposes an `EstimationQuery` brief into modules and tasks, with no tools and no hours. | `GenerateResult`: every line is ungrounded and has `engineer_days=null`, plus `agent_trace`. |
| `POST /v1/estimate/agent/hours` | Hybrid: deterministic per-task consensus over `historical_task` chunks (`app/rag/task_hours.py`). The recovery agent re-searches only tasks with no match, contradictory analogs or low reliability. | `TaskHoursResult` plus the recovery `agent_trace`. |

Both requests accept optional `model`, `reasoning_effort` and `persona`. The hours
endpoint also accepts `max_iterations`, `search_top_k` and
`search_distance_threshold`. Omitted values fall back to the `AGENT_*` and
`TASK_HOURS_*` settings. The agent needs `OPENAI_API_KEY` (500 otherwise), and the
hours phase needs an ingested `historical_task` corpus
(`scripts/build_task_corpus.py`).

### Estimation graph (LangGraph)

`POST /v1/estimate/graph` (estimate API key, 10 requests/minute per key) runs the
estimation flow as a LangGraph `StateGraph` (`app/graph/`):

```
START → extract_requirements → classify_components
      ─Send, one branch per component─▶ search_component ×N ─join─▶
      generate_estimate → validate_and_consolidate → END
                                          └─ needs_review + GRAPH_HITL_ENABLED → human_review (interrupt) → END
```

- **State** (`app/graph/state.py`): a `TypedDict` where `errors` is an accumulator
  (`operator.add`) and `budget_matches` uses a keyed reducer (`merge_budget_matches`)
  that replaces a component's matches instead of appending twice, so a retried
  branch or a resume never duplicates rows.
- **Nodes** (`app/graph/nodes.py`): three structured LLM calls through
  `LLMWrapper`, using `GRAPH_EXTRACTION_MODEL` for extraction and classification
  and `GRAPH_GENERATION_MODEL` for the estimate. Retrieval reuses
  `app/rag/agent_retrieval.py` over `historical_task` chunks. The final step is a
  deterministic validation that sets `status` to `validated` or `needs_review`
  through a conditional edge.
- **Parallel search**: the components are searched concurrently (Send API),
  at most `GRAPH_SEARCH_MAX_CONCURRENCY` at a time. `GRAPH_SEARCH_PARALLEL=false`
  restores the sequential `search_budgets` node (baseline / rollback). Measure
  both with `uv run python scripts/bench_graph_search.py`.
- **Resilience** (`app/graph/resilience.py`, `app/services/circuit_breaker.py`):
  transient errors (429, timeout, 5xx, connection) are retried per node with
  exponential backoff + jitter (`GRAPH_RETRY_*`); each attempt has a timeout
  (`GRAPH_NODE_TIMEOUT_S`, `GRAPH_SEARCH_TIMEOUT_S`); an in-process circuit breaker
  per dependency (`llm:<provider>`, `retrieval`) fails fast once it opens
  (`GRAPH_BREAKER_*`). When retries are exhausted or a circuit is open the node
  falls back: extraction/classification and the estimate retry on `FALLBACK_MODEL`;
  if that fails too the estimate is computed deterministically from the references
  (median ÷ 8h) and forced to `needs_review`; a failed search branch becomes a soft
  failure in `errors`. Unrecoverable transient failures answer 503 + `Retry-After`.
- **Human review** (`GRAPH_HITL_ENABLED`, off by default): a `needs_review` run
  pauses at `human_review` (`interrupt()`). `POST /v1/estimate/graph` then returns
  `state="paused"` with a `pending_gate` (estimate, issues, matches). Resume it with
  `POST /v1/estimate/graph/{estimation_id}/resume`
  (`{"validated": true, "estimate_overrides": {...}, "comment": "..."}`; 409 if nothing
  is pending) and read it any time with `GET /v1/estimate/graph/{estimation_id}/state`.
  Overriding `components` re-derives `total_engineer_days`. Needs the Postgres
  checkpointer (pooled, so a resume days later reconnects).
- **Checkpointer** (`app/graph/checkpointer.py`): an `AsyncPostgresSaver` on the
  same database as `DATABASE_URL`. On startup it creates its `checkpoint*` tables
  next to pgvector. `estimation_id` is the `thread_id`. If Postgres is unreachable,
  only this endpoint answers 503.
- **Observability** (`app/graph/observability.py`): Logfire records one span per
  node (one `search_component` span per parallel branch) plus FastAPI and httpx
  spans. Nothing is exported without `LOGFIRE_TOKEN`.

Async psycopg does not support Windows' default `ProactorEventLoop`. Outside
Docker on Windows the checkpointer fails at startup and the endpoint answers 503.
Inside Docker (Linux) it works. To run the graph locally use the CLI, which picks
a compatible event loop:

```powershell
uv run python scripts/run_graph_s13.py --memory --stub   # no database; needs OPENAI_API_KEY
uv run python scripts/run_graph_s13.py                   # Postgres checkpointer + real retrieval
uv run python scripts/run_graph_s13.py --memory --stub --sequential   # baseline search
uv run python scripts/run_graph_s13.py --memory --stub --hitl         # human gate, auto-approved
```

### Supervisor manual (Sesión 14)

`POST /v1/estimate/supervisor` ejecuta la misma secuencia de estimación como una
topología supervisor/workers. A diferencia del grafo lineal, un router estructurado
lee el estado y elige dinámicamente el siguiente agente mediante
`StateGraph` + `Command(goto=..., update=...)`; no usa `create_supervisor`.
La respuesta expone `routing_history`, y cada decisión también queda en el evento
estructurado `supervisor_route`.

Los cuatro workers reutilizan los nodos existentes: extracción/clasificación,
búsqueda de presupuestos, consolidación del estimado y validación. El guard del
router bloquea agentes prematuros o repetidos y usa una secuencia determinista si
el LLM falla o su decisión no es legal. Sus endpoints de estado y reanudación son
`GET /v1/estimate/supervisor/{id}/state` y
`POST /v1/estimate/supervisor/{id}/resume`. El gate S14 pausa cuando detecta baja
confianza, componentes fuera del rango plausible o poco grounding; no depende de
`GRAPH_HITL_ENABLED`, que sigue perteneciendo al grafo S13.

Configura `SUPERVISOR_ROUTER_MODEL` (por defecto `gpt-4o-mini`) y
`SUPERVISOR_MAX_STEPS` (por defecto `8`). Los umbrales se controlan mediante
`SUPERVISOR_CONFIDENCE_THRESHOLD` y `SUPERVISOR_MIN_GROUNDED_RATIO`; las allowlists
por worker se auditan antes del despacho y `SUPERVISOR_PRIVILEGE_STRICT=true` hace
que una violación detenga la ejecución. Con `SUPERVISOR_COMPETITION_ENABLED=true`
el paso de estimación ejecuta además un estimador conservador y otro agresivo en
paralelo más un sintetizador que devuelve un rango (nunca una media); la divergencia
entre ambos penaliza la confianza (`SUPERVISOR_DIVERGENCE_PENALTY`) y puede activar
la revisión humana. Con `SUPERVISOR_PERSISTENCE_ENABLED=true` se añade un
`persistence_agent`, único con permiso de escritura (`save_estimate`, irreversible),
que actúa tras el gate: cada intento pasa por `guard_action` (permiso, argumentos,
mismo `estimation_id` que la ejecución y aprobación humana) y queda auditado aunque
se deniegue o aplace. El grafo comparte el checkpointer Postgres,
con ids `s14:<estimation_id>` para mantener separados sus estados del endpoint
`/graph`. La guía, el runner reproducible y las pruebas están en
[exercises/session-14/README.md](./exercises/session-14/README.md) y
`tests/test_supervisor_graph.py` / `tests/test_estimate_supervisor.py`; los casos
edge del flujo HITL están en `exercises/session-14/edge_cases/` y
`tests/test_supervisor_hitl_edge_cases.py`.

## Sesión 08 — Indexación vectorial y operación

La migración deja `chunks` **sin índice vectorial** a propósito: el sequential scan es el baseline contra el que se mide el impacto del índice. Los índices HNSW (`vector` y `halfvec`) se crean en vivo con los snippets de `scripts/sql_s08/`; IVFFlat queda fuera de alcance.

### Scripts Python (`scripts/*_s08.py`)

Se ejecutan con `docker compose run --rm ai-service python scripts/<script>`. Reutilizan la configuración, la sesión async, el embedder y la misma query que `/search` (`cosine_search_statement`). `s08_common.py` es un módulo compartido.

| Script | Qué hace |
|---|---|
| `measure_baseline_s08.py` | Latencia SQL de las queries del benchmark (warm-up + 2 mediciones). Ejecutar antes y después de crear el índice. Imprime el literal pgvector de la primera query. |
| `sweep_ef_search_s08.py` | Barre `hnsw.ef_search` en [10..200] y mide latencia y recall contra la verdad de fondo (sequential scan forzado). Marca la recomendación con ★. |
| `compare_indexes_s08.py` | Compara el índice `vector` y el `halfvec` (forzados por expresión): top-5, overlap y latencias. |
| `report_index_sizes_s08.py` | Tipo, tamaño, `idx_scan` y último uso de cada índice de `chunks`. |
| `insert_synthetic_chunks_s08.py` | Inserta chunks sintéticos con embeddings reales (default 100; `30000` para que el baseline sea medible). Limpieza: `DELETE FROM documents WHERE document_type = 'synthetic_test';` |

### Snippets SQL (`scripts/sql_s08/`)

```powershell
# Archivo completo (desde la raíz del repo):
Get-Content ai-service/scripts/sql_s08/01_create_hnsw.sql | docker compose exec -T vector-db psql -U estimator -d estimator
# Interactivo (pegar bloques):
docker compose exec vector-db psql -U estimator -d estimator
```

| Orden | Snippet | Qué hace |
|---|---|---|
| 1 | `01_create_hnsw.sql` | Índice HNSW (`vector_cosine_ops`, m=16, ef_construction=128) |
| 2 | `02_test_antipatron.sql` | Antipatrón silencioso `<=>` vs `<->` con `EXPLAIN ANALYZE` |
| 3 | `03_create_halfvec.sql` | Índice halfvec sobre `(embedding::halfvec(1536))` |
| 4 | `04_monitoring_queries.sql` | Monitorización con `pg_stat_user_indexes` |
| 5 | `05_maintenance_cycle.sql` | ANALYZE → VACUUM → REINDEX CONCURRENTLY |
| 99 | `99_revert_live_session.sql` | Vuelve al baseline sin índice vectorial |

Secuencia típica: `insert_synthetic_chunks_s08.py 30000` → `measure_baseline_s08.py` (seq scan) → `01_create_hnsw.sql` → `measure_baseline_s08.py` (HNSW) → `sweep_ef_search_s08.py`.

Si un índice vectorial tiene `idx_scan = 0` tras servir queries semánticas, casi seguro el operador de la query no coincide con la operator class del índice (p. ej. `<->` contra `vector_cosine_ops`).
