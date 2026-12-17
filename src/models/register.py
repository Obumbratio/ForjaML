"""Registro del mejor modelo en MLflow Model Registry usando aliases."""

import argparse
from dataclasses import dataclass

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from sklearn.base import BaseEstimator

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    get_mlflow_tracking_uri,
)

SELECTION_METRIC = "roc_auc"


@dataclass(frozen=True)
class RegisterResult:
    """Resumen del registro de un modelo en el MLflow Model Registry."""

    model_name: str
    model_version: str
    alias: str
    run_id: str
    roc_auc: float
    model_uri: str


def find_best_run(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    metric_name: str = SELECTION_METRIC,
) -> tuple[str, float]:
    """Busca en el experimento el run con mayor métrica de evaluación en test."""
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experimento no encontrado en MLflow: '{experiment_name}'")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric_name} DESC"],
    )
    candidate_runs = [run for run in runs if metric_name in run.data.metrics]
    if not candidate_runs:
        raise ValueError(
            f"No se encontraron runs con la métrica '{metric_name}' en '{experiment_name}'."
        )

    best_run = candidate_runs[0]
    return best_run.info.run_id, float(best_run.data.metrics[metric_name])


def register_best_model(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = STAGING_ALIAS,
) -> RegisterResult:
    """Registra el run con mayor ROC-AUC en test y le asigna el alias indicado."""
    best_run_id, best_roc_auc = find_best_run(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        metric_name=SELECTION_METRIC,
    )

    mlflow.set_tracking_uri(tracking_uri)
    source_uri = f"runs:/{best_run_id}/model"
    model_version = mlflow.register_model(model_uri=source_uri, name=model_name)

    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=model_name,
        alias=alias,
        version=str(model_version.version),
    )

    return RegisterResult(
        model_name=model_name,
        model_version=str(model_version.version),
        alias=alias,
        run_id=best_run_id,
        roc_auc=best_roc_auc,
        model_uri=f"models:/{model_name}@{alias}",
    )


def load_staging_model(
    tracking_uri: str = MLFLOW_TRACKING_URI,
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = STAGING_ALIAS,
) -> BaseEstimator:
    """Carga el modelo registrado desde models:/<model_name>@<alias>."""
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{model_name}@{alias}"
    return mlflow.sklearn.load_model(model_uri)


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI para registrar el mejor modelo."""
    parser = argparse.ArgumentParser(
        description="Registra el mejor modelo de churn por ROC-AUC con alias staging."
    )
    parser.add_argument(
        "--tracking-uri",
        default=get_mlflow_tracking_uri(),
        help=f"URI de MLflow (default: MLFLOW_TRACKING_URI o {MLFLOW_TRACKING_URI}).",
    )
    parser.add_argument(
        "--experiment-name",
        default=MLFLOW_EXPERIMENT_NAME,
        help=f"Nombre del experimento (por defecto: {MLFLOW_EXPERIMENT_NAME}).",
    )
    parser.add_argument(
        "--model-name",
        default=REGISTERED_MODEL_NAME,
        help=f"Nombre del modelo registrado (por defecto: {REGISTERED_MODEL_NAME}).",
    )
    parser.add_argument(
        "--alias",
        default=STAGING_ALIAS,
        help=f"Alias a asignar a la versión ganadora (por defecto: {STAGING_ALIAS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = register_best_model(
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        alias=args.alias,
    )
    print(f"Modelo registrado: {result.model_name} (v{result.model_version})")
    print(f"Alias asignado:    @{result.alias} -> {result.model_uri}")
    print(f"Run ganador:       {result.run_id} (ROC-AUC={result.roc_auc:.4f})")
