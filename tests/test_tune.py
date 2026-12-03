"""Pruebas rápidas para src.models.tune con Optuna, DuckDB y MLflow SQLite temporales."""

from pathlib import Path

from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from src.config import MLFLOW_EXPERIMENT_NAME, sqlite_uri_from_path
from src.features.feature_store import ID_INDEX_NAME, write_features
from src.models.tune import tune_xgboost


def _synthetic_feature_table(n_neg: int = 45, n_pos: int = 15) -> pd.DataFrame:
    """Genera un dataset sintético desbalanceado para pruebas rápidas de tuning."""
    rng = np.random.default_rng(42)
    n_rows = n_neg + n_pos
    y = np.array([0] * n_neg + [1] * n_pos)

    tenure = np.where(y == 0, rng.uniform(24, 60, n_rows), rng.uniform(1, 12, n_rows))
    monthly = np.where(y == 0, rng.uniform(20, 55, n_rows), rng.uniform(70, 110, n_rows))
    total = tenure * monthly
    num_services = np.where(y == 0, rng.integers(3, 7, n_rows), rng.integers(1, 4, n_rows))

    ids = [f"CUST-{idx:04d}" for idx in range(n_rows)]
    return pd.DataFrame(
        {
            "tenure": tenure.astype(float),
            "MonthlyCharges": monthly.astype(float),
            "TotalCharges": total.astype(float),
            "num_services": num_services.astype(float),
            "Churn": y.astype(int),
        },
        index=pd.Index(ids, name=ID_INDEX_NAME),
    )


def test_tune_xgboost_logs_nested_trials_and_final_model(tmp_path: Path) -> None:
    """Verifica run padre, runs anidados por trial y run final con signature en SQLite."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri = sqlite_uri_from_path(tmp_path / "mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()
    write_features(_synthetic_feature_table(), version="v1", db_path=db_path)

    result = tune_xgboost(
        feature_version="v1",
        n_trials=2,
        cv_folds=2,
        db_path=db_path,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
    )

    assert result.n_trials == 2
    assert result.parent_run_id != result.final_run_id
    assert 0.0 <= result.best_cv_roc_auc <= 1.0
    assert set(result.test_metrics.keys()) == {"roc_auc", "f1", "precision", "recall"}

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
    assert experiment is not None

    parent_run = client.get_run(result.parent_run_id)
    assert parent_run.data.tags["feature_version"] == "v1"
    assert parent_run.data.tags["run_role"] == "optuna_study"
    assert "best_cv_roc_auc" in parent_run.data.metrics

    nested_runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{result.parent_run_id}'",
    )
    assert len(nested_runs) == 2
    for child in nested_runs:
        assert "cv_roc_auc" in child.data.metrics
        assert child.data.tags["feature_version"] == "v1"
        assert "max_depth" in child.data.params

    final_run = client.get_run(result.final_run_id)
    assert final_run.data.tags["feature_version"] == "v1"
    assert final_run.data.tags["run_role"] == "final_tuned_model"
    assert final_run.data.tags["optuna_parent_run_id"] == result.parent_run_id
    assert "best_cv_roc_auc" in final_run.data.metrics
    assert set(result.test_metrics.keys()).issubset(final_run.data.metrics.keys())
    assert "max_depth" in final_run.data.params

    model_info = get_model_info(f"runs:/{result.final_run_id}/model")
    assert model_info.signature is not None
    assert model_info.signature.inputs is not None
    assert model_info.signature.outputs is not None
