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
4. **Patrón de competición (opcional).** Con `SUPERVISOR_COMPETITION_ENABLED=true`
   (o `--compete` en el runner) el nodo `estimate_generator` mantiene su nombre,
   router y privilegios, pero tras la estimación con grounding ejecuta el subgrafo
   `competition.py`:

   ```text
             ┌──▶ conservative_estimator ──┐
   START ────┤      (risk-first)           ├──▶ synthesizer ──▶ END
             └──▶ aggressive_estimator ────┘
                    (reuse-first)
   ```

   Ambos estimadores corren en paralelo sobre la misma evidencia (componentes,
   referencias y anclas de consenso) sin ver la propuesta del otro, y aplican
   criterios distintos: fricción de integración, alcance abierto, compliance e
   incógnitas frente a reutilización, alcance cerrado y analogías históricas.
   `compute_divergence` mide la distancia entre totales con aritmética pura
   (`ratio = spread / midpoint`). El sintetizador tiene prohibido promediar:
   devuelve un rango `[low, high]`, los supuestos que lo mueven y las preguntas
   abiertas que lo cerrarían. El rango se añade a `estimate.range` y
   `estimate.open_questions`, y `coherence_validator` resta
   `SUPERVISOR_DIVERGENCE_PENALTY * ratio` a la confianza, de modo que una
   divergencia amplia puede disparar por sí sola la revisión humana. La respuesta
   HTTP expone `proposals`, `divergence` y `synthesis`.
5. **Hardening de sandboxing (opcional).** `sandbox.py` acota las acciones con
   efectos más allá de la allowlist de lectura. Con
   `SUPERVISOR_PERSISTENCE_ENABLED=true` (o `--sandbox`) el grafo añade
   `human_review_gate → persistence_agent → END`:
   - **Riesgo por herramienta y escritura aislada.** `TOOL_RISK` clasifica cada
     herramienta como `read`, `write` o `irreversible`; `save_estimate` es la única
     irreversible y solo la tiene `persistence_agent` (`AGENT_TOOL_GRANTS`).
     `verify_tool_grants()` se ejecuta al construir el grafo y falla si un permiso
     apunta a una herramienta sin riesgo declarado o sin implementación.
   - **`guard_action` antes de ejecutar** (código determinista): permiso, forma de
     los argumentos, *tenancy* (el `estimation_id` de la acción y de sus argumentos
     debe ser el de la ejecución en curso), nunca persistir una estimación
     rechazada y, para acciones irreversibles, aprobación humana registrada
     (`approve` o `adjust`); sin ella la acción queda aplazada.
   - **Gate obligatorio.** El validador encola la escritura (`persist_requested`),
     que es motivo de pausa: la revisión humana autoriza el guardado.
   - **Auditoría de toda intención con efectos.** `execute_guarded` registra
     `agent_privilege_denied`, `agent_action_deferred` y `agent_action` con riesgo,
     digest y preview con claves sensibles ocultas. El destino de escritura es
     inyectable; por defecto no toca la base de datos (`persistence_would_write`).
   La respuesta HTTP expone `saved`. No hay aislamiento de proceso ni de SO.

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
| `app/graph/supervisor/competition.py` | Subgrafo conservador vs agresivo + sintetizador. |
| `app/graph/supervisor/sandbox.py` | Riesgo por herramienta, guarda de escrituras y auditoría. |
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
SUPERVISOR_COMPETITION_ENABLED=false
SUPERVISOR_DIVERGENCE_PENALTY=0.4
SUPERVISOR_PERSISTENCE_ENABLED=false
```

Demo completamente local y determinista (sin credenciales LLM ni PostgreSQL):

```powershell
uv run python scripts/run_supervisor_s14.py --demo --out exercises/session-14/example_run_edge_case.txt
```

`--violate` añade un intento de herramienta deliberadamente denegado para mostrar
la allowlist y el evento de auditoría. `--compete` activa el patrón de competición
(en `--demo` con propuestas guionizadas de 130d y 210d). `--sandbox` activa la
persistencia protegida; combinado con `--violate` intenta además una escritura con
otro `estimation_id`, que la guarda deniega. Para ejecución real se puede usar
`--stub --memory` con el corpus local y un saver en memoria; sin `--memory`, el
runner usa el checkpointer PostgreSQL configurado. `--decision` acepta
`approve`, `adjust` o `reject`.

Pruebas offline desde la raíz:

```powershell
uv run pytest tests/test_supervisor_graph.py tests/test_supervisor_privilege.py tests/test_supervisor_gate.py tests/test_estimate_supervisor.py tests/test_supervisor_competition.py tests/test_supervisor_sandbox.py tests/test_supervisor_hitl_edge_cases.py
```

## Testing del flujo HITL con transcripciones edge case

`exercises/session-14/edge_cases/` contiene una transcripción por señal del gate y
un control:

| Fichero | Señales que debe disparar |
|---|---|
| `low_confidence.txt` | Confianza bajo el umbral (alcance abierto, componentes con análogo). |
| `out_of_historical_range.txt` | Componente fuera del rango plausible de sus referencias. |
| `no_precedent.txt` | Sin precedente histórico (y, en consecuencia, confianza baja). |
| `mixed_signals.txt` | Las tres a la vez. |
| `happy_path.txt` | Ninguna: control que no debe pausar. |

`tests/test_supervisor_hitl_edge_cases.py` ejecuta los cuatro agentes **reales**
sobre cada fichero; solo se sustituyen el LLM (guionizado por escenario y
comprobando que recibe la transcripción) y el backend de búsqueda (horas
históricas fijas). Así las señales las calculan el validador y el gate de
producción. Los tests verifican invariantes, no rutas concretas:

- cada edge case pausa con **exactamente** sus motivos y el control no pausa;
- la pausa se lee desde el checkpointer con un grafo recién compilado y se puede
  reanudar desde él;
- `approve`, `adjust` (recalcula el total) y `reject` quedan reflejados en el
  estado final con una única fila `review_decision` auditada;
- cada especialista se ejecuta una vez y en orden de dependencias, sin superar
  `SUPERVISOR_MAX_STEPS` ni generar violaciones de privilegio;
- un segundo `resume` sobre una ejecución terminada no altera el resultado, y por
  HTTP devuelve `409`.

Contra el modelo y el corpus reales se usan los mismos ficheros:

```powershell
uv run python scripts/run_supervisor_s14.py --stub --memory --transcript exercises/session-14/edge_cases/mixed_signals.txt
```
