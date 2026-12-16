"""Configuración centralizada de MLflow y serving para ForjaML."""

from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path

import mlflow

PACKAGE_NAME = "forjaml"
FALLBACK_APP_VERSION = "0.1.0"

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "forjaml-churn"
REGISTERED_MODEL_NAME = "forjaml-churn"
STAGING_ALIAS = "staging"

PREDICTION_THRESHOLD_ENV_VAR = "FORJAML_THRESHOLD"
DEFAULT_PREDICTION_THRESHOLD = 0.5

PREDICTION_LOG_ENV_VAR = "FORJAML_PREDICTION_LOG"
DEFAULT_PREDICTION_LOG_PATH = Path("logs/predictions.jsonl")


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


def sqlite_uri_from_path(db_path: Path | str) -> str:
    """Construye una URI SQLite compatible con SQLAlchemy/MLflow en cualquier SO."""
    return f"sqlite:///{Path(db_path).resolve().as_posix()}"


def configure_mlflow(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> str:
    """Configura la URI de tracking de MLflow y activa o crea el experimento."""
    mlflow.set_tracking_uri(tracking_uri)
    if artifact_location is not None and mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(name=experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)
    return tracking_uri
