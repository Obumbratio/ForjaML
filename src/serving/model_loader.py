"""Carga del modelo registrado desde MLflow Model Registry para serving."""

import logging
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import unquote

import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    configure_mlflow,
)

logger = logging.getLogger(__name__)

MLFLOW_TRACKING_URI_ENV_VAR = "MLFLOW_TRACKING_URI"
SQLITE_URI_PREFIX = "sqlite:///"


class ProbabilisticModel(Protocol):
    """Contrato mínimo de un clasificador capaz de devolver probabilidades."""

    def predict_proba(self, X: Any) -> Any:
        """Devuelve probabilidades por clase."""


@dataclass(frozen=True)
class LoadedModel:
    """Modelo cargado en memoria junto con sus metadatos del Model Registry."""

    model: ProbabilisticModel
    model_name: str
    model_alias: str
    model_version: str
    run_id: str | None
    loaded_at: datetime


def resolve_tracking_uri(tracking_uri: str | None = None) -> str:
    """Resuelve el tracking URI: argumento explícito > env MLFLOW_TRACKING_URI > config."""
    if tracking_uri:
        return tracking_uri
    env_uri = os.getenv(MLFLOW_TRACKING_URI_ENV_VAR)
    if env_uri:
        return env_uri
    return MLFLOW_TRACKING_URI


def _extract_sqlite_db_path(tracking_uri: str) -> Path | None:
    """Extrae la ruta de archivo de un URI sqlite:/// (relativa, Windows o Linux)."""
    if not tracking_uri.startswith(SQLITE_URI_PREFIX):
        return None
    raw_path = tracking_uri[len(SQLITE_URI_PREFIX) :].split("?", 1)[0]
    raw_path = unquote(raw_path)
    if not raw_path or raw_path == ":memory:":
        return None
    return Path(raw_path)


def _validate_sqlite_db_exists(tracking_uri: str) -> None:
    """Verifica que exista el archivo SQLite antes de inicializar MLflow."""
    db_path = _extract_sqlite_db_path(tracking_uri)
    if db_path is not None and not db_path.exists():
        raise FileNotFoundError(
            f"No existe la base de MLflow en {db_path}; define {MLFLOW_TRACKING_URI_ENV_VAR}"
        )


def _validate_probabilistic_model(model: Any, model_uri: str) -> ProbabilisticModel:
    """Verifica que el objeto cargado exponga un método invocable predict_proba."""
    predict_proba = getattr(model, "predict_proba", None)
    if not callable(predict_proba):
        raise TypeError(
            f"El modelo cargado desde '{model_uri}' ({type(model).__name__}) "
            "no implementa el método predict_proba."
        )
    return model


def load_model_from_registry(
    model_name: str = REGISTERED_MODEL_NAME,
    model_alias: str = STAGING_ALIAS,
    tracking_uri: str | None = None,
) -> LoadedModel:
    """Resuelve el alias en MLflow y carga esa versión exacta por models:/<name>/<version>."""
    start = time.perf_counter()
    resolved_uri = resolve_tracking_uri(tracking_uri)
    _validate_sqlite_db_exists(resolved_uri)
    configure_mlflow(tracking_uri=resolved_uri)

    client = MlflowClient(tracking_uri=resolved_uri)
    try:
        model_version_info = client.get_model_version_by_alias(
            name=model_name,
            alias=model_alias,
        )
    except MlflowException as exc:
        raise LookupError(
            f"No se encontró el modelo '{model_name}' con alias '@{model_alias}' "
            f"en '{resolved_uri}'."
        ) from exc

    version = str(model_version_info.version)
    model_uri = f"models:/{model_name}/{version}"
    raw_model = mlflow.sklearn.load_model(model_uri)
    model = _validate_probabilistic_model(raw_model, model_uri)

    loaded_at = datetime.now(UTC)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "Modelo cargado desde MLflow: %s@%s (version=%s, run_id=%s) en %.1f ms",
        model_name,
        model_alias,
        version,
        model_version_info.run_id,
        elapsed_ms,
    )

    return LoadedModel(
        model=model,
        model_name=model_name,
        model_alias=model_alias,
        model_version=version,
        run_id=model_version_info.run_id,
        loaded_at=loaded_at,
    )
