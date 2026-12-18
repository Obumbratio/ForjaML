# ForjaML

![CI](https://github.com/Obumbratio/ForjaML/actions/workflows/ci.yml/badge.svg)

Pipeline modular de Machine Learning para portafolio enfocado en la predicción de abandono de clientes (*churn*) en telecomunicaciones.

## Definición del problema

- **Tipo de problema:** Clasificación binaria supervisada.
- **Dataset:** [Telco Customer Churn (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (`WA_Fn-UseC_-Telco-Customer-Churn.csv`), ubicado localmente en `data/raw/`.
- **Variable objetivo (Target):** `Churn` — indica si el cliente abandonó el servicio (`1` = `Yes`, `0` = `No`).
- **Métrica principal:** **ROC-AUC** (*Area Under the Receiver Operating Characteristic Curve*), elegida por ser robusta frente al desbalance de clases y evaluar la capacidad del modelo para rankear clientes según su probabilidad de abandono.

## Estructura del proyecto

```text
ForjaML/
├── data/
│   ├── raw/            # Dataset original (ignorado por Git)
│   └── processed/      # Datos procesados (ignorado por Git)
├── examples/           # Payloads de ejemplo para la API
├── notebooks/          # Análisis exploratorio y experimentos
├── scripts/            # Scripts operativos (smoke test)
├── src/
│   ├── data/           # Carga y limpieza inicial de datos
│   ├── features/       # Ingeniería de variables y feature store (DuckDB)
│   ├── models/         # Entrenamiento, tuning (Optuna) y registro (MLflow)
│   └── serving/        # API FastAPI, schemas, preprocesamiento y logging
├── tests/              # Pruebas unitarias (Fase 1 y serving)
├── pyproject.toml      # Dependencias y configuración (uv)
└── README.md
```

## Configuración y pruebas

1. Coloca el archivo `WA_Fn-UseC_-Telco-Customer-Churn.csv` dentro de `data/raw/`.
2. Sincroniza el entorno con `uv` (Python 3.11):

```bash
uv sync
```

3. Ejecuta las pruebas unitarias:

```bash
uv run pytest
```

## API de serving

La API de inferencia (FastAPI) carga al arrancar el modelo registrado en MLflow (`models:/forjaml-churn@staging`), valida el payload con Pydantic v2, reutiliza `build_features` para garantizar paridad entre entrenamiento e inferencia y registra cada predicción en formato JSONL.

### Cómo levantar la API

Asegúrate de tener un modelo registrado con el alias `@staging` en `sqlite:///mlflow.db` y ejecuta:

```powershell
uv run uvicorn src.serving.app:app --port 8000
```

La documentación interactiva (Swagger UI) queda disponible en `http://localhost:8000/docs`.

### Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | URI del tracking/registry de MLflow desde donde se carga el modelo `@staging`. |
| `FORJAML_THRESHOLD` | `0.5` | Umbral de decisión en `[0.0, 1.0]` para clasificar como `churn` (`1`) o `no_churn` (`0`). |
| `FORJAML_PREDICTION_LOG` | `logs/predictions.jsonl` | Ruta del archivo JSONL donde se registra cada predicción exitosa. |
| `FORJAML_CORS_ORIGINS` | `http://localhost:3000,http://localhost:8501` | Lista de orígenes CORS permitidos separados por comas (`GET` y `POST`). |
| `FORJAML_LOG_LEVEL` | `INFO` | Nivel de logging del servicio (`DEBUG`, `INFO`, `WARNING`, `ERROR`). |

### Ejemplo de request y respuesta (`POST /predict`)

Request (`examples/sample_request.json`):

```json
{
  "gender": "Female",
  "SeniorCitizen": 0,
  "Partner": "Yes",
  "Dependents": "No",
  "tenure": 1,
  "PhoneService": "No",
  "MultipleLines": "No phone service",
  "InternetService": "DSL",
  "OnlineSecurity": "No",
  "OnlineBackup": "Yes",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "No",
  "StreamingMovies": "No",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85,
  "TotalCharges": 29.85
}
```

Respuesta (`200 OK`):

```json
{
  "prediction": 1,
  "label": "churn",
  "churn_probability": 0.8174,
  "confidence": 0.8174,
  "threshold": 0.5,
  "model_version": "2"
}
```

### Smoke test

Con la API levantada en `http://localhost:8000`, verifica `/health`, `/model-info` y `/predict` contra el modelo real:

```powershell
uv run python scripts/smoke_test.py
```

También puedes apuntar a otra URL base con `--url`:

```powershell
uv run python scripts/smoke_test.py --url http://localhost:8000
```

## Docker y CI/CD

El proyecto cuenta con un `Makefile` portable (Windows y Linux), `Dockerfile` multi-stage, `docker-compose.yml` (MLflow + API) y pipelines de GitHub Actions (`ci.yml` y `deploy.yml`). El detalle completo de arquitectura, decisiones y resultados está en [docs/FASE3.md](docs/FASE3.md).

Comandos más usados:

```powershell
make help                                   # Lista todos los targets disponibles
make test                                   # Ejecuta la suite de pruebas con pytest
make up                                     # Construye y levanta MLflow + API en Docker
make train MLFLOW_URI=http://localhost:5000 # Entrena, optimiza y registra @staging en Compose
make smoke                                  # Verifica /health, /model-info y /predict
```

## Cloud (GCP + Terraform)

La API está desplegada en **Google Cloud Run** (`forjaml-uriel-01`, `us-central1`) con infraestructura declarada en `infra/terraform/`, modelos servidos desde GCS y promoción automática `dev -> prod` vía GitHub Actions y Workload Identity Federation. El detalle completo está en [docs/FASE4.md](docs/FASE4.md).

- **Dev:** https://forjaml-api-dev-yryjus3orq-uc.a.run.app
- **Prod:** https://forjaml-api-prod-yryjus3orq-uc.a.run.app

Comandos habituales (Terraform corre en Docker vía la función `tf` desde `infra/terraform/`):

```powershell
# Planificar y aplicar un entorno (dev o prod)
cd infra/terraform
tf init -reconfigure "-backend-config=envs/dev.gcs.tfbackend"
tf plan "-var-file=envs/dev.tfvars" "-out=dev.tfplan"
tf apply dev.tfplan

# Publicar el modelo @staging en el bucket GCS del entorno (desde la raíz del repo)
uv run python -m scripts.publish_model --bucket forjaml-uriel-01-forjaml-dev
```
