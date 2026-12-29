# Evaluación y dashboard

## Lanzar la evaluación

Con el servicio IA y sus dependencias disponibles, corpus histórico ingestado y
`AI_SERVICE_TOKEN` y `ESTIMATE_API_KEY` configurados, ejecuta desde `ai-service/`:

```powershell
uv run --env-file ..\.env python -m eval.run_eval --base-url http://localhost:8000 --limit 1
```

La URL debe ser accesible desde el equipo que ejecuta el comando; en Docker
Compose el puerto IA se publica con el override de desarrollo. Omite `--limit 1`
para ejecutar todo el [golden set](../ai-service/eval/golden_set.json), o usa
`--case ID` para seleccionar un caso. Se llama al modelo real y puede generar
coste. La salida se guarda en `ai-service/eval/reports/report-*.json`; el comando
devuelve 0 solo si pasan todos los casos.

En `metrics`, `within_range_rate` es la proporción dentro del rango aceptable;
`mean_absolute_error` mide el error medio en jornadas de ingeniería;
`abstention_correct` indica si todas las abstenciones evaluadas fueron correctas;
y `mean_latency_ms` es la latencia media. `null` significa que no hay datos
evaluables, no que la prueba haya pasado. Los casos con errores HTTP o de
transporte cuentan como fallidos, pero no se incluyen en las tasas de casos
evaluados. Los valores y rangos de referencia son manuales y requieren validación.

## Generar y leer el dashboard

El panel procesa eventos `request_completed` de los logs **JSON** del servicio
(`APP_ENV=production`); los logs de texto de desarrollo no son compatibles.
Con tráfico ya registrado, desde la raíz del repositorio:

```powershell
New-Item -ItemType Directory -Force ai-service\eval\reports | Out-Null
docker compose logs --no-color --no-log-prefix ai-service |
    Set-Content -Encoding UTF8 ai-service\eval\reports\production.log
Set-Location ai-service
uv run python -m eval.dashboard --log-file eval\reports\production.log `
    --html eval\reports\dashboard.html --json eval\reports\dashboard.json
Start-Process eval\reports\dashboard.html
```

La captura de logs puede contener datos sensibles: consérvala de forma segura.
El panel es una instantánea; hay que regenerarlo para incluir tráfico nuevo.
Muestra el número de peticiones, la tasa de respuestas distintas de HTTP 200, la
latencia media y p95, y el coste medio estimado, tanto globalmente como por ruta.
También muestra las últimas 60 peticiones. `n/a` indica ausencia de datos.

El coste no es la factura: excluye embeddings, llamadas que evitan el wrapper y
uso que el proveedor no devuelve. Las sondas `/health` no se incluyen. Más
detalles de configuración y limitaciones en el [README del servicio IA](../ai-service/README.md).
