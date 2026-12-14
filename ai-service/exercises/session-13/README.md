# Sesión 13 — El flujo de estimación como grafo de LangGraph

El flujo de estimación pasa a ser un **grafo explícito de LangGraph** dentro del servicio IA. De
puertas afuera no cambia nada: el endpoint recibe una transcripción y devuelve una estimación
estructurada con su `status`. El backend de negocio (`business-backend`) sigue llamando a
`POST /api/v1/estimate` y no ve lo que hay debajo.

```
START → extract_requirements → classify_components → search_budgets
      → generate_estimate → validate_and_consolidate → (arista condicional) → END
```

## Dónde está cada pieza

| Fichero | Qué es |
|---|---|
| `app/graph/state.py` | Estado tipado (`TypedDict`) con dos reducers acumuladores: `budget_matches` y `errors`, ambos `Annotated[..., operator.add]`. |
| `app/graph/nodes.py` | Los cinco nodos (`estado → actualización parcial`), cada uno dentro de `logfire.span("node: …")`. |
| `app/graph/build.py` | `build_graph(checkpointer)` cablea y compila el grafo. `run_graph(...)` lo ejecuta con `thread_id = estimation_id` dentro del span `estimation graph`. |
| `app/graph/checkpointer.py` | Checkpointer `AsyncPostgresSaver` sobre el Postgres del proyecto (reutiliza `DATABASE_URL`). |
| `app/graph/observability.py` | Configuración de **Logfire**: spans propios más instrumentación de FastAPI y httpx. |
| `app/schemas/graph_estimation.py` | Contrato HTTP: petición y respuesta. |
| `app/routers/estimate_graph.py` | `POST /v1/estimate/graph`: recibe la transcripción y devuelve la estimación y el `status`. |
| `scripts/run_graph_s13.py` | Ejecuta el grafo desde la consola e imprime el estado final y el `trace_id`. |

## Persistencia (Nivel 2.1)

- En el `lifespan` de `app/main.py` se abre el checkpointer, se construye el grafo y se guarda en
  `app.state.graph`. Si Postgres no está disponible, solo este endpoint responde 503.
- `await checkpointer.setup()` crea sus tablas en el primer arranque, junto a las de pgvector:
  `checkpoints`, `checkpoint_writes`, `checkpoint_blobs` y `checkpoint_migrations`.
- Cada ejecución usa como **`thread_id` el identificador de la estimación** (`estimation_id`). Si la
  petición no lo envía, se genera un UUID, que se devuelve en la respuesta. El estado guardado se
  puede consultar con `graph.get_state({"configurable": {"thread_id": estimation_id}})`.

## Observabilidad (Nivel 2.2): **Logfire**

Usamos **Pydantic Logfire**, no LangSmith: el servicio se apoya en LiteLLM, Instructor y FastAPI,
no en LangChain. Una ejecución produce **una traza** con esta forma:

```
POST /v1/estimate/graph              (span de FastAPI; en el script: run_graph_s13 …)
└─ estimation graph <estimation_id>  (atributos: estimation_id, status)
   ├─ node: extract_requirements     └─ POST api.openai.com …  (httpx)
   ├─ node: classify_components      └─ POST api.openai.com …
   ├─ node: search_budgets           └─ POST api.openai.com /embeddings …
   ├─ node: generate_estimate        └─ POST api.openai.com …
   └─ node: validate_and_consolidate
```

`tests/test_graph.py::test_run_graph_emits_one_trace_with_a_span_per_node` verifica, sin red, que
hay un único `trace_id` y que los cinco spans `node: …` son hijos del span del grafo.

Sin token, los spans se ejecutan pero no se exportan, así que el servicio funciona igual. Para
exportarlos, crea un *write token* en <https://logfire.pydantic.dev> y añádelo a `.env`:

```dotenv
LOGFIRE_TOKEN=pylf_v1_...
```

`Settings.LOGFIRE_TOKEN` lo lee tanto en local (`uv run`) como en Docker (`env_file`).

## Traza completa sobre `sample_transcript_complex.txt`

La transcripción está en `exercises/session-12/sample_transcript_complex.txt` (es la ruta por
defecto del script).

```powershell
# Ejecución completa: stack arriba y corpus de tareas ingerido
docker compose up -d
docker compose exec ai-service python scripts/build_task_corpus.py --ingest
docker compose exec ai-service python scripts/run_graph_s13.py --out exercises/session-13/example_run_complex.txt

# Alternativa sin base de datos (MemorySaver + retrieval enlatado); necesita OPENAI_API_KEY
uv run python scripts/run_graph_s13.py --memory --stub --out exercises/session-13/example_run_complex.txt
```

Al terminar, el script imprime `logfire trace_id: …`. Pégalo en el buscador de Logfire
(`trace_id = '…'`) para abrir la traza y copiar su enlace como entregable.

## Tests

Sin red, sin claves y sin base de datos: el grafo se ejecuta con `MemorySaver`, un `LLMWrapper`
falso y un backend de retrieval falso.

```powershell
uv run pytest tests/test_graph.py tests/test_estimate_graph_endpoint.py -v
```
