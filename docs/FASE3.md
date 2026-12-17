# Fase 3 — Contenerización, calidad automatizada y CI/CD

## 1. Resumen

En la Fase 3 se empaquetó y automatizó **ForjaML** para que el proyecto ejecute de forma idéntica y reproducible en **desarrollo local (Windows)**, en **Docker (Linux)** y en **GitHub Actions (CI/CD)**. Esto incluye linting/formateo unificado con `ruff`, hooks de `pre-commit`/`pre-push`, imagen Docker multi-stage ligera sin CUDA, orquestación local de MLflow + API con Docker Compose, automatización portable con `Makefile` y pipelines de integración y publicación continua hacia GHCR.

---

## 2. Qué se construyó

| Archivo | Qué hace |
|---|---|
| `Dockerfile` | Build multi-stage (`python:3.11-slim-bookworm`): etapa `builder` con `ghcr.io/astral-sh/uv:0.13` y caché de `uv sync --frozen --no-dev --no-install-project`; etapa `runtime` mínima sin `uv`, solo `libgomp1`, usuario no-root `forjaml` (`uid 1000`), `/app/logs`, `HEALTHCHECK` cada 30 s vía `urllib` y arranque con `uvicorn`. |
| `.dockerignore` | Excluye `.git`, `.venv`, cachés, `data/`, `mlruns/`, `mlflow.db*`, `logs/`, `notebooks/`, `tests/`, `*.md`, `.github/` y `.pre-commit-config.yaml` para mantener el contexto de build mínimo y limpio. |
| `docker-compose.yml` | Levanta dos servicios: `mlflow` (`ghcr.io/mlflow/mlflow:v3.18.0`, backend SQLite en volumen nombrado `mlflow-data`, `--serve-artifacts`, `--allowed-hosts` y healthcheck) y `api` (`build: .`, conectado a `http://mlflow:5000` esperando `service_healthy`, con `./logs:/app/logs`). |
| `.pre-commit-config.yaml` | Instala hooks de `pre-commit` (`ruff-check --fix` y `ruff-format` en `v0.17.7`, más higiene de YAML/TOML/whitespace y bloqueo de archivos > 1 MB) y de `pre-push` (`uv run pytest -q`). |
| `.gitattributes` | Fija `* text=auto eol=lf` para almacenar todos los archivos de texto con finales de línea LF entre Windows y Linux. |
| `Makefile` | Interfaz uniforme y portable (Windows GNU Make + Linux CI) sin bashismos, con 13 targets `.PHONY` (`help`, `install`, `lint`, `format`, `test`, `features`, `train`, `serve`, `docker-build`, `up`, `down`, `smoke`, `compare`). |
| `.github/workflows/ci.yml` | Pipeline de CI en Pull Requests hacia `main` y `workflow_dispatch` con tres jobs secuenciales: `lint` (`ruff`), `test` (`pytest`) y `docker` (build + verificación de HTTP `503` con `"model_loaded": false` sin MLflow). |
| `.github/workflows/deploy.yml` | Pipeline de CD en `push` a `main` (ignorando `**.md` y `docs/**`) y `workflow_dispatch`: construye y publica `ghcr.io/obumbratio/forjaml-api` (`latest` + SHA corto) en GHCR y dispara opcionalmente el webhook de Render si existe `RENDER_DEPLOY_HOOK_URL`. |
| `scripts/compare_predictions.py` | Script con `httpx` que compara `/model-info` (`model_name`, `model_version`) y `/predict` (ejemplo base + variantes `Contract="Two year", tenure=60` y `tenure=0`, tolerancia `1e-6`) entre la API local y Docker. |
| `src/config.py` | Centraliza variables de entorno de serving (`FORJAML_*`) y `get_mlflow_tracking_uri()`; en `configure_mlflow` ignora cualquier `artifact_location` local cuando la URI es `http://`/`https://` para que el servidor remoto use `mlflow-artifacts:/`. |
| `src/serving/model_loader.py` | Valida antes de inicializar MLflow que cualquier URI `sqlite:///` (relativa, Windows o Linux) apunte a un archivo existente; si no existe, lanza `FileNotFoundError` en milisegundos sin bloquear el `lifespan`. |

*(Además se configuró `ruff` y `pre-commit` en `pyproject.toml`, se separó `xgboost==3.2.0` para no-Linux y `xgboost-cpu==3.2.0` para Linux en `pyproject.toml`/`uv.lock` eliminando `nvidia-nccl-cu12`, y se ajustó `.gitignore` para ignorar `/data/` sin ocultar `src/data/`.)*

---

## 3. Cómo levantar todo desde cero con Docker

Requisitos previos: Docker Desktop en ejecución, `uv sync` ejecutado y el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` en `data/raw/`.

```powershell
# 1. Construye y levanta MLflow (puerto 5000) + API (puerto 8000)
make up

# 2. Genera features, entrena baselines, optimiza con Optuna y registra @staging en el MLflow de Compose
make train MLFLOW_URI=http://localhost:5000

# 3. Reinicia la API para que cargue el modelo @staging recién registrado
docker compose restart api

# 4. Verifica /health, /model-info y /predict contra el contenedor
make smoke
```

### Verificación opcional de paridad (local vs. Docker)

Para confirmar que el mismo modelo produce exactamente las mismas probabilidades en Windows (`xgboost`) y en Docker Linux (`xgboost-cpu`):

```powershell
# Terminal 1: levanta la API local en el puerto 8001 conectada al mismo MLflow de Compose
$env:MLFLOW_TRACKING_URI = "http://localhost:5000"
uv run uvicorn src.serving.app:app --port 8001

# Terminal 2: compara /model-info y los 3 casos de /predict (tolerancia 1e-6)
make compare
```

Para apagar el stack al terminar: `make down`.

---

## 4. Resultados verificados

- **Tamaño de la imagen Docker (`forjaml-api`):**
  - **343 MB** comprimida (peso real transferido al registry GHCR).
  - **~1.5 GB** descomprimida en disco en Docker Desktop (sin binarios CUDA / `nvidia-nccl-cu12`).
- **Paridad Docker vs. local (`scripts/compare_predictions.py`):** **4/4 OK** (`/model-info` + 3 casos de `/predict`):
  - Ejemplo base (`examples/sample_request.json`): probabilidad **`0.8174`** → **`churn`**.
  - Variante contrato `Two year` + `tenure=60`: probabilidad **`0.1959`** → **`no_churn`**.
- **Modelo registrado en el MLflow de Compose:** `xgboost` optimizado con Optuna, **`ROC-AUC` en test = `0.8456`** (idéntico al obtenido en la Fase 1).
- **Ejecución de CI en GitHub Actions:**
  - `lint`: **17 s**
  - `test`: **42 s** (**63 tests** en verde)
  - `docker`: **3 min** (build + validación de `/health` → `503` sin modelo)

---

## 5. Flujo CI/CD

```text
Pull Request -> main
  └─ ci.yml: lint (ruff) -> test (pytest) -> docker (build + GET /health == 503 sin modelo)

Merge / push -> main (omitiendo **.md y docs/**)
  └─ deploy.yml: build-and-push -> GHCR (ghcr.io/obumbratio/forjaml-api:latest y :sha)
                                -> deploy (POST RENDER_DEPLOY_HOOK_URL si existe el secreto; si no, omitido)
```

- **Protección de rama (`main`):** configurada mediante *ruleset* en GitHub; requiere Pull Request antes de integrar y que los 3 status checks obligatorios (`lint`, `test`, `docker`) pasen en verde.
- **Concurrencia:** `ci.yml` cancela ejecuciones obsoletas por rama (`cancel-in-progress: true`), mientras que `deploy.yml` serializa despliegues sobre `deploy-main` sin cancelar uno en curso (`cancel-in-progress: false`).

---

## 6. Decisiones de diseño

| Decisión | Por qué |
|---|---|
| `xgboost-cpu==3.2.0` solo en Linux (misma versión exacta que `xgboost==3.2.0` en Windows) | Elimina CUDA y `nvidia-nccl-cu12` (~460 MB menos en imagen Docker y CI) preservando compatibilidad binaria y paridad numérica exacta de los modelos entrenados en Windows. |
| `Dockerfile` multi-stage sin `uv` en `runtime` y usuario no-root (`forjaml`, uid `1000`) | Reduce superficie de ataque y tamaño final, aprovecha caché de capas de dependencias (`pyproject.toml` + `uv.lock` antes del código) y evita ejecutar el proceso como `root`. |
| Servidor MLflow propio en `docker-compose.yml` con `--serve-artifacts` y `--allowed-hosts` | Permite que el cliente en Windows y el contenedor `api` compartan tracking y artefactos por HTTP (`mlflow-artifacts:/`) sin depender de rutas locales del host, cumpliendo la validación de `Host` de MLflow 3 (`mlflow:5000`). |
| La imagen Docker no incluye el modelo | Desacopla el ciclo de vida del código del ciclo de vida del modelo; una nueva versión promovida a `@staging` se despliega sin reconstruir la imagen. |
| CI valida `GET /health` → `503` (`model_loaded: false`) sin modelo | Comprueba en cada PR que la imagen arranca limpiamente, responde al healthcheck y maneja el estado degradado sin depender de secretos ni de un servidor MLflow externo en CI. |
| `ruff` en `pre-commit` y `pytest` en `pre-push` | Mantiene los commits instantáneos con feedback inmediato de estilo/linting y reserva la suite completa de tests antes de publicar cambios al remoto. |
| GHCR como container registry | Integración nativa con GitHub Actions mediante `GITHUB_TOKEN` (`packages: write`), sin gestionar credenciales ni cuentas de terceros. |
| `.gitattributes` con `* text=auto eol=lf` | Evita conflictos CRLF/LF entre Windows y Linux, previniendo errores en scripts, Dockerfiles y workflows de GitHub Actions. |

---

## 7. Problemas encontrados y solución

1. **`.gitignore` con `data/` ocultaba `src/data/`:** una regla sin barra inicial ignora cualquier subcarpeta llamada `data` en todo el árbol. **Solución:** cambiar la regla a `/data/` (anclada a la raíz) y verificar con un clon limpio que `src/data/` se descarga correctamente.
2. **Arranque bloqueado en Docker sin `MLFLOW_TRACKING_URI`:** al usar el default `sqlite:///mlflow.db` sin el archivo presente en el contenedor, MLflow reintentaba inicializar el engine durante minutos bloqueando el `lifespan` y dejando `/health` sin respuesta. **Solución:** validar la existencia del archivo SQLite en `src/serving/model_loader.py` antes de llamar a MLflow para fallar en milisegundos con `FileNotFoundError` y que `/health` responda `503`.
3. **`mlflow.db` local contenía rutas de Windows (`file:///C:/...`):** montar el SQLite local dentro de Linux hacía inaccesibles los artefactos del modelo. **Solución:** levantar un servidor MLflow dedicado en `docker-compose.yml` con `--serve-artifacts` y reentrenar/registrar contra `http://localhost:5000`.
4. **`astral-sh/setup-uv` no publica la etiqueta corta `v10`:** el workflow de CI fallaba al resolver la acción. **Solución:** fijar la versión completa `astral-sh/setup-uv@v10.4.2` en `.github/workflows/ci.yml`.
5. **`make` no viene incluido en Windows:** los targets del `Makefile` no podían ejecutarse directamente en PowerShell. **Solución:** instalar GNU Make con `winget install ezwinports.make` y recargar el `PATH` en la terminal.
