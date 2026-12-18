"""Configuración centralizada de MLflow y serving para ForjaML."""

import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import mlflow

PACKAGE_NAME = "forjaml"
FALLBACK_APP_VERSION = "0.1.0"

MLFLOW_TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "forjaml-churn"
REGISTERED_MODEL_NAME = "forjaml-churn"
STAGING_ALIAS = "staging"

PREDICTION_THRESHOLD_ENV_VAR = "FORJAML_THRESHOLD"
DEFAULT_PREDICTION_THRESHOLD = 0.5

PREDICTION_LOG_ENV_VAR = "FORJAML_PREDICTION_LOG"
DEFAULT_PREDICTION_LOG_PATH = Path("logs/predictions.jsonl")

CORS_ORIGINS_ENV_VAR = "FORJAML_CORS_ORIGINS"
DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://localhost:8501"

LOG_LEVEL_ENV_VAR = "FORJAML_LOG_LEVEL"
DEFAULT_LOG_LEVEL = "INFO"

MODEL_URI_ENV_VAR = "FORJAML_MODEL_URI"


def get_app_version() -> str:
    """Devuelve la versión instalada del paquete forjaml o el valor de respaldo."""
    try:
        return version(PACKAGE_NAME)
    except PackageNotFoundError:
        return FALLBACK_APP_VERSION


def get_prediction_threshold() -> float:
    """Lee el umbral de decisión desde FORJAML_THRESHOLD (default 0.5) validando [0, 1]."""
    raw_value = os.getenv(PREDICTION_THRESHOLD_ENV_VAR)
    if raw_value is None or not raw_value.strip():
        return DEFAULT_PREDICTION_THRESHOLD

    try:
        threshold = float(raw_value)
    except ValueError as exc:
        raise ValueError(
            f"{PREDICTION_THRESHOLD_ENV_VAR} debe ser numérico, se recibió: {raw_value!r}"
        ) from exc

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"{PREDICTION_THRESHOLD_ENV_VAR} debe estar entre 0.0 y 1.0, se recibió: {threshold}"
        )
    return threshold


def get_prediction_log_path() -> Path:
    """Lee la ruta del archivo JSONL de predicciones desde FORJAML_PREDICTION_LOG."""
    raw_path = os.getenv(PREDICTION_LOG_ENV_VAR)
    if raw_path is None or not raw_path.strip():
        return DEFAULT_PREDICTION_LOG_PATH
    return Path(raw_path.strip())


def get_cors_origins() -> list[str]:
    """Devuelve la lista de orígenes CORS permitidos desde FORJAML_CORS_ORIGINS."""
    raw_origins = os.getenv(CORS_ORIGINS_ENV_VAR, DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]


def get_log_level() -> str:
    """Lee el nivel de logging desde FORJAML_LOG_LEVEL (default INFO)."""
    raw_level = os.getenv(LOG_LEVEL_ENV_VAR)
    if raw_level is None or not raw_level.strip():
        return DEFAULT_LOG_LEVEL
    return raw_level.strip().upper()


def get_model_uri() -> str | None:
    """Lee el URI del modelo desde FORJAML_MODEL_URI o devuelve None si no está definida."""
    raw_uri = os.getenv(MODEL_URI_ENV_VAR)
    if raw_uri is None or not raw_uri.strip():
        return None
    return raw_uri.strip()


def sqlite_uri_from_path(db_path: Path | str) -> str:
    """Construye una URI SQLite compatible con SQLAlchemy/MLflow en cualquier SO."""
    return f"sqlite:///{Path(db_path).resolve().as_posix()}"


def get_mlflow_tracking_uri() -> str:
    """Lee la URI de tracking de MLflow desde MLFLOW_TRACKING_URI o usa el default local."""
    env_uri = os.getenv(MLFLOW_TRACKING_URI_ENV_VAR)
    if env_uri is None or not env_uri.strip():
        return MLFLOW_TRACKING_URI
    return env_uri.strip()


def _is_remote_tracking_uri(tracking_uri: str) -> bool:
    """Indica si el tracking URI apunta a un servidor MLflow remoto por HTTP/HTTPS."""
    return tracking_uri.startswith(("http://", "https://"))


def configure_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> str:
    """Configura la URI de tracking de MLflow y activa o crea el experimento."""
    mlflow.set_tracking_uri(tracking_uri)
    if (
        artifact_location is not None
        and not _is_remote_tracking_uri(tracking_uri)
        and mlflow.get_experiment_by_name(experiment_name) is None
    ):
        mlflow.create_experiment(name=experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)
    return tracking_uri
