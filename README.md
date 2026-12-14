# Estimador CAG

Sistema de estimación de proyectos compuesto por dos servicios autocontenidos, orquestados con Docker Compose desde la raíz del repositorio.

## Estructura del repositorio

```
estimador-cag/
├── business-backend/        # Rails 8 (frontend + backend de negocio)
│   ├── Dockerfile           # imagen autocontenida (gemas + código + Tailwind, usuario no root)
│   ├── bin/docker-entrypoint # ejecuta `db:prepare` y arranca el servidor
│   └── README.md
├── ai-service/              # FastAPI (servicio IA)
│   ├── Dockerfile           # imagen autocontenida (python slim + uvicorn, usuario no root)
│   ├── docker-entrypoint.sh # aplica `alembic upgrade head` y arranca uvicorn
│   ├── app/                 # código del servicio
│   ├── alembic/             # migraciones de la base vectorial
│   ├── data/ scripts/ evals/ exercises/ examples/ tests/
│   ├── streamlit_app.py     # cliente Streamlit (usa la imagen del servicio IA)
│   ├── pyproject.toml       # dependencias (uv)
│   └── README.md
├── .env.example             # plantilla de variables (SÍ se versiona)
├── .env                     # valores reales (NO se versiona; está en .gitignore)
├── docker-compose.yml       # orquestación estricta: solo business-backend publica puertos
└── docker-compose.dev.yml   # override de desarrollo (puertos, código montado, Streamlit)
```

Cada servicio lleva dentro todo lo que necesita para construirse, ejecutarse y probarse; la raíz solo contiene la orquestación (`docker-compose.yml` y su override de desarrollo), la plantilla de variables y la documentación transversal.

| Carpeta | Stack | Documentación |
|---|---|---|
| [`ai-service/`](ai-service/) | FastAPI, PostgreSQL + pgvector, Redis, LangGraph | [ai-service/README.md](ai-service/README.md) |
| [`business-backend/`](business-backend/) | Rails 8, PostgreSQL | [business-backend/README.md](business-backend/README.md), [business-backend/ARCHITECTURE.md](business-backend/ARCHITECTURE.md) |

Otros ficheros de la raíz: [arquitectura-actual.md](arquitectura-actual.md) (diagramas y trace de la arquitectura), `.github/` (CI) y `.agents/` (skills del asistente).

## Arrancar con Docker Compose

Requisitos: Docker Desktop con Docker Compose y una API key de OpenAI o Anthropic.

Desde la raíz del repositorio, crea `.env` si todavía no existe y añade la clave del proveedor:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

`.env` está en `.gitignore`: nunca lo subas. Lo que se versiona es `.env.example`, sin valores reales.

## Variables de entorno

[`.env.example`](.env.example) es la plantilla con **todas** las claves; `docker compose` la lee desde la raíz tanto para interpolar `docker-compose.yml` como (`env_file`) para inyectarla en el servicio IA. Las principales:

| Variable | Quién la usa | Para qué |
|---|---|---|
| `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` | servicio IA | Proveedor LLM (al menos uno) |
| `AI_SERVICE_PORT` | compose (override de desarrollo) | Puerto del host donde `docker-compose.dev.yml` publica el servicio IA (por defecto 8000); el compose estricto no publica ninguno |
| `AI_SERVICE_TOKEN` | servicio IA y Rails | Secreto compartido backend → servicio IA (cabecera `X-Service-Token`), **obligatorio con Docker Compose** (se niega a arrancar sin él). Vacío solo desactiva la comprobación fuera de Docker (tests, `uv run uvicorn`). Genera uno con `openssl rand -hex 32` |
| `RETRIEVAL_API_KEY` / `ESTIMATE_API_KEY` | servicio IA y Rails | Claves por router (`X-API-Key`); Rails envía `ESTIMATE_API_KEY` |
| `POSTGRES_USER` / `POSTGRES_PASSWORD` / `POSTGRES_DB` | compose | Base relacional de Rails (`postgres`) |
| `VECTOR_DB_USER` / `VECTOR_DB_PASSWORD` / `VECTOR_DB_NAME` | compose | Base vectorial pgvector (`vector-db`); compose construye el `DATABASE_URL` del servicio IA con ellas |
| `ESTIMATOR_API_BASE_URL` | Rails, streamlit | Cómo se alcanza el servicio IA: `http://ai-service:8000`, por **nombre de servicio** y no `localhost` (dentro de un contenedor `localhost` es el propio contenedor). Compose ya lo fija; fuera de Docker usa `http://localhost:8000` |

Rails recibe `AI_SERVICE_TOKEN` y `ESTIMATE_API_KEY` y las credenciales de su base de datos desde este mismo `.env` (por interpolación del compose), así que no hace falta un `.env` aparte en `business-backend/`.

> Si ya tenías datos en los volúmenes de PostgreSQL, no cambies `POSTGRES_*` ni `VECTOR_DB_*`: las bases ya creadas conservan las credenciales con las que se inicializaron.

Arranca los servicios desde la raíz del proyecto:

```powershell
docker compose up -d --build
docker compose ps
```

El [`docker-compose.yml`](docker-compose.yml) raíz es **estricto** (el que sirve de referencia para producción) y levanta cinco servicios en la misma red interna:

| Servicio | Carpeta | Qué es | Puerto host |
|---|---|---|---|
| `business-backend` | `business-backend/` | Rails 8; llama al servicio IA en `http://ai-service:8000`. **Único servicio con `ports:`** | 3000 |
| `ai-service` | `ai-service/` | API FastAPI; aplica las migraciones de Alembic al arrancar. **Sin `ports:` a propósito** | — |
| `postgres` | — | PostgreSQL 16, base relacional de Rails | — |
| `vector-db` | — | PostgreSQL 16 + pgvector, base vectorial del servicio IA | — |
| `redis` | — | Redis Stack (cachés CAG) | — |

El servicio IA, las bases de datos y Redis **no publican nada al host**: solo se alcanzan por nombre de servicio desde dentro de la red de Compose, y el servicio IA además exige `X-Service-Token` en todo salvo `/health`. `business-backend` no arranca hasta que `postgres` y `ai-service` están `healthy` (`depends_on: condition: service_healthy`).

- Interfaz: http://localhost:3000 (healthcheck en `/up`)

Comprobaciones rápidas de la frontera de seguridad:

```powershell
curl.exe --max-time 3 http://localhost:8000/health            # debe fallar: el puerto 8000 no está publicado
docker compose exec business-backend curl -s http://ai-service:8000/health   # sí responde, por nombre de servicio
```

El primer build de `business-backend` compila gemas nativas y puede tardar varios minutos. Al arrancar, Rails ejecuta `db:prepare` sobre `postgres`. El compose pasa a Rails la URL de la API, `AI_SERVICE_TOKEN`, `ESTIMATE_API_KEY` y las credenciales de su base de datos desde el `.env` de la raíz (no carga ese `.env` entero: contiene un `DATABASE_URL` del servicio IA que Rails interpretaría como suyo).

Para levantar solo una parte, indica los servicios (Compose arranca también sus dependencias):

```powershell
docker compose up -d --build ai-service                    # solo el servicio IA (+ vector-db y redis)
docker compose up -d --build business-backend              # todo el sistema
```

### Modo desarrollo

El override [`docker-compose.dev.yml`](docker-compose.dev.yml) publica lo que en producción sería un agujero y monta el código para recarga en caliente:

```powershell
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d --build
```

| | Estricto | + override de desarrollo |
|---|---|---|
| Servicio IA en el host | no accesible | `localhost:8000` (+ `/docs`) |
| BBDD vectorial (`vector-db`) | interna | `localhost:5433` |
| BBDD relacional (`postgres`) | interna | `localhost:5434` |
| Redis / RedisInsight | interna | `localhost:6379` / `localhost:8001` |
| Código | dentro de la imagen | bind mount |
| Recarga | no | `--reload` (uvicorn) y `bin/dev` (Rails) |
| Streamlit | no existe | `localhost:8501` |

Si tienes un `docker-compose.override.yml` local (por ejemplo un bundle de CA corporativa), añádelo como tercer `-f`: un `-f` explícito desactiva su carga automática. Usa el fichero estricto como referencia de «cómo va a producción».

Arranca siempre desde la raíz del repositorio. Para consultar PostgreSQL, los logs o ejecutar los tests de Rails:

```powershell
docker compose exec vector-db psql -U estimator -d estimator -c "SELECT version();"
docker compose exec postgres psql -U postgres estimator_web_development
docker compose logs -f ai-service business-backend
docker compose exec -e RAILS_ENV=test business-backend bash -c "bin/rails db:prepare && bin/rails test"
```

Detén los servicios con `docker compose down`. Esto conserva los datos de los volúmenes de PostgreSQL (`docker compose down -v` **sí** los borra, incluido el corpus vectorial ya embebido).

## Desarrollo y tests del servicio IA

Los comandos de Python se ejecutan desde `ai-service/`, que tiene su propio `pyproject.toml` y `uv.lock`:

```powershell
cd ai-service
uv sync --all-groups
uv run pytest
```

`ai-service/app/config.py` lee el `.env` de la raíz (`../.env`); un `ai-service/.env` opcional lo sobrescribe. La CI (`.github/workflows/ci.yml`) ejecuta los tests con `working-directory: ai-service`.

El detalle del servicio (persistencia, recuperación híbrida, agente, grafo, supervisor, operación vectorial) está en [ai-service/README.md](ai-service/README.md).
