"""Configuración centralizada de MLflow para ForjaML."""

from pathlib import Path

import mlflow

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "forjaml-churn"
REGISTERED_MODEL_NAME = "forjaml-churn"
STAGING_ALIAS = "staging"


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
