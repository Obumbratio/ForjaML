# syntax=docker/dockerfile:1

# =============================================================================
# Etapa 1: builder — instala dependencias de producción con uv y prepara el código
# =============================================================================
FROM python:3.11-slim-bookworm AS builder

# Copia el binario de uv fijando la misma versión mayor.menor instalada localmente (0.13)
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

# Compila bytecode, evita hardlinks entre capas y usa el Python 3.11 del sistema
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Copia solo los manifiestos primero para aprovechar la caché de dependencias de Docker
COPY pyproject.toml uv.lock ./

# Instala únicamente dependencias de producción (en Linux resuelve xgboost-cpu sin CUDA)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Copia el código fuente y los payloads de ejemplo necesarios para la API
COPY src/ ./src/
COPY examples/ ./examples/


# =============================================================================
# Etapa 2: runtime — imagen mínima sin uv ejecutando como usuario no-root
# =============================================================================
FROM python:3.11-slim-bookworm AS runtime

# Instala únicamente libgomp1 (requerido por XGBoost para OpenMP) y limpia caché de apt
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Crea usuario y grupo no-root (uid/gid 1000) para ejecutar el servicio de forma segura
RUN groupadd --gid 1000 forjaml \
    && useradd --uid 1000 --gid 1000 --create-home --shell /bin/bash forjaml

WORKDIR /app

# Copia el entorno virtual y el código desde builder asignando propietario forjaml
COPY --from=builder --chown=forjaml:forjaml /app/.venv /app/.venv
COPY --from=builder --chown=forjaml:forjaml /app/src /app/src
COPY --from=builder --chown=forjaml:forjaml /app/examples /app/examples

# Crea el directorio de logs con permisos para el usuario no-root
RUN mkdir -p /app/logs && chown forjaml:forjaml /app/logs

# Activa el virtualenv en PATH y configura el entorno de ejecución de la API
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FORJAML_PREDICTION_LOG=/app/logs/predictions.jsonl

USER forjaml

EXPOSE 8000

# Verifica /health cada 30s usando urllib (falla con código 1 si responde 503 sin modelo)
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request; resp = urllib.request.urlopen('http://localhost:8000/health', timeout=3); sys.exit(0 if resp.status == 200 else 1)"]

# Arranca la API FastAPI escuchando en todas las interfaces en el puerto 8000
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000"]
