MLFLOW_URI ?= sqlite:///mlflow.db
IMAGE ?= forjaml-api
TAG ?= local

.DEFAULT_GOAL := help

.PHONY: help install lint format test features train serve docker-build up down smoke compare

help: ## Lista los targets disponibles con su descripción
	@uv run python -c "import re, pathlib; [print(f'{m[0]:<15} {m[1]}') for m in re.findall(r'(?m)^([a-zA-Z0-9_-]+):.*## (.+)', pathlib.Path('Makefile').read_text(encoding='utf-8'))]"

install: ## Sincroniza el entorno y dependencias con uv
	uv sync

lint: ## Ejecuta ruff check y verifica el formato sin modificar archivos
	uv run ruff check .
	uv run ruff format --check .

format: ## Corrige errores auto-reparables y formatea el código con ruff
	uv run ruff check . --fix
	uv run ruff format .

test: ## Ejecuta la suite de pruebas con pytest
	uv run pytest -q

features: ## Genera features desde data/raw y las registra en DuckDB
	uv run python -m src.features.build_features

train: features ## Ejecuta features, train --all, tune y register contra MLFLOW_URI
	uv run python -m src.models.train --all --tracking-uri $(MLFLOW_URI)
	uv run python -m src.models.tune --tracking-uri $(MLFLOW_URI)
	uv run python -m src.models.register --tracking-uri $(MLFLOW_URI)

serve: ## Levanta la API FastAPI en modo desarrollo en el puerto 8000
	uv run uvicorn src.serving.app:app --reload --port 8000

docker-build: ## Construye la imagen Docker de la API ($(IMAGE):$(TAG))
	docker build -t $(IMAGE):$(TAG) .

up: ## Levanta el stack MLflow + API con Docker Compose
	docker compose up -d --build

down: ## Detiene y elimina los contenedores de Docker Compose
	docker compose down

smoke: ## Ejecuta el smoke test contra la API levantada
	uv run python scripts/smoke_test.py

compare: ## Compara predicciones entre la API local y Docker
	uv run python scripts/compare_predictions.py
