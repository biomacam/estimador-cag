# Sesión 14 — Supervisor manual, privilegios y revisión humana

La estimación de la Sesión 13 sigue disponible en `POST /v1/estimate/graph`.
Esta sesión añade una topología paralela que reutiliza los nodos existentes y hace
visible el enrutado: un supervisor lee el estado y elige dinámicamente el siguiente
worker mediante `StateGraph` + `Command`. No se usa `create_supervisor`.

## Grafo y enrutado

```text
START → supervisor ──Command(goto)──┬→ requirements_extractor ─┐
                ↑                  ├→ budget_searcher ─────────┤
                └── retorno estático├→ estimate_generator ─────┤
                                   ├→ coherence_validator ────┘
                                   └→ human_review_gate → END
```

Los workers son especialistas en una unidad de trabajo:

| Agente | Trabajo | Herramientas permitidas |
|---|---|---|
| `requirements_extractor` | Extrae requisitos y clasifica componentes. | Ninguna |
| `budget_searcher` | Busca referencias históricas. | `search_budgets` |
| `estimate_generator` | Consolida la estimación y calcula horas. | `derive_task_hours` |
| `coherence_validator` | Comprueba rangos, totales y grounding. | `validate_estimate` |

El esquema `SupervisorDecision` limita la respuesta del router. Una guarda rechaza
destinos prematuros o repetidos; si el LLM falla, la elección no es legal o se
alcanza `SUPERVISOR_MAX_STEPS`, la traza indica el fallback utilizado.
`routing_history` contiene destino, motivo y origen (`llm`, `fallback` o `limit`),
y también se emite el evento estructurado `supervisor_route`.

## Requisitos implementados

1. **Supervisor explícito y observable.** `supervisor.py` toma decisiones
   tipadas y entrega el control con `Command`; el `StateGraph` conecta los agentes
   y devuelve el estado consolidado.
2. **Revisión humana por señales.** `human_review_gate` pausa antes de finalizar
   si la confianza está bajo `SUPERVISOR_CONFIDENCE_THRESHOLD`, hay componentes
   fuera del rango plausible o el grounding está bajo
   `SUPERVISOR_MIN_GROUNDED_RATIO`. Si no hay señales, continúa automáticamente.
   La reanudación admite `approve`, `adjust` o `reject`. Este gate es independiente
   de `GRAPH_HITL_ENABLED`, que solo controla el grafo de la Sesión 13.
3. **Mínimo privilegio y auditoría.** `guarded_dispatch` verifica la allowlist del
   worker antes de ejecutar una herramienta. Cada intento registra agente, paso,
   herramienta, preview/digest de argumentos, resultado y duración en el evento
   `agent_action`. Los intentos denegados también emiten `agent_privilege_denied` y
   nunca llegan al dispatcher. El preview tiene un límite configurable
   (`SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS`); `SUPERVISOR_PRIVILEGE_STRICT=true`
   convierte la denegación en error.

Los reducers de estado usan claves estables para que reanudar un checkpoint no
duplique entradas de rutas o auditoría. El checkpointer PostgreSQL es compartido
con el grafo existente, pero los hilos S14 usan `s14:<estimation_id>`.

## Implementación

| Archivo | Responsabilidad |
|---|---|
| `app/graph/supervisor/state.py` | Estado y reducers de trazabilidad. |
| `app/graph/supervisor/schemas.py` | Decisión tipada del router. |
| `app/graph/supervisor/supervisor.py` | Selección, guardas, fallback y `Command`. |
| `app/graph/supervisor/agents.py` | Workers con registro de acciones. |
| `app/graph/supervisor/privilege.py` | Allowlists, despacho protegido y auditoría. |
| `app/graph/supervisor/gate.py` | Señales, interrupción y decisiones humanas. |
| `app/graph/supervisor/build.py` | Construcción del `StateGraph`. |
| `app/routers/estimate_supervisor.py` | Inicio, estado y reanudación HTTP. |
| `app/schemas/supervisor_estimation.py` | Contratos del endpoint. |
| `scripts/run_supervisor_s14.py` | Runner de demostración y trazas locales. |

## API

- `POST /v1/estimate/supervisor`: recibe `transcript` y opcionalmente
  `estimation_id`; devuelve la estimación, el estado, `routing_history`, las
  contribuciones de los agentes y las violaciones de privilegio.
- `GET /v1/estimate/supervisor/{estimation_id}/state`: devuelve el checkpoint y
  los datos de una revisión pendiente.
- `POST /v1/estimate/supervisor/{estimation_id}/resume`: responde a la pausa con
  `decision` (`approve`, `adjust` o `reject`), `estimate_overrides` opcional y
  `comment` opcional.

Los endpoints requieren `X-API-Key` con `ESTIMATE_API_KEY`. El transcript debe
tener entre 100 y 50.000 caracteres. La ruta de revisión no se activa con un flag:
depende del resultado de las señales del gate.

## Configuración, runner y pruebas

```dotenv
SUPERVISOR_ROUTER_MODEL=gpt-4o-mini
SUPERVISOR_MAX_STEPS=8
SUPERVISOR_CONFIDENCE_THRESHOLD=0.6
SUPERVISOR_MIN_GROUNDED_RATIO=0.5
SUPERVISOR_PRIVILEGE_STRICT=false
SUPERVISOR_AUDIT_ARGS_PREVIEW_CHARS=200
```

Demo completamente local y determinista (sin credenciales LLM ni PostgreSQL):

```powershell
uv run python scripts/run_supervisor_s14.py --demo --out exercises/session-14/example_run_edge_case.txt
```

`--violate` añade un intento de herramienta deliberadamente denegado para mostrar
la allowlist y el evento de auditoría. Para ejecución real se puede usar
`--stub --memory` con el corpus local y un saver en memoria; sin `--memory`, el
runner usa el checkpointer PostgreSQL configurado. `--decision` acepta
`approve`, `adjust` o `reject`.

Pruebas offline desde la raíz:

```powershell
uv run pytest tests/test_supervisor_graph.py tests/test_supervisor_privilege.py tests/test_supervisor_gate.py tests/test_estimate_supervisor.py
```
