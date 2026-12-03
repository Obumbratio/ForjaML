"""Pruebas rápidas para src.models.train con DuckDB y MLflow SQLite temporales."""

from pathlib import Path

from mlflow.models import get_model_info
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import sqlite_uri_from_path
from src.features.feature_store import ID_INDEX_NAME, write_features
from src.models.train import (
    EXPERIMENT_NAME,
    SUPPORTED_MODELS,
    build_model,
    compute_scale_pos_weight,
    train_all_models,
    train_model,
)


def _synthetic_feature_table(n_neg: int = 45, n_pos: int = 15) -> pd.DataFrame:
    """Genera un conjunto sintético desbalanceado para pruebas rápidas de entrenamiento."""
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


def _temp_mlflow_config(tmp_path: Path) -> tuple[str, str]:
    """Crea rutas temporales de SQLite y artefactos para aislar MLflow en tests."""
    tracking_uri = sqlite_uri_from_path(tmp_path / "mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()
    return tracking_uri, artifact_location


def test_imbalance_configuration_in_models() -> None:
    """Verifica StandardScaler+class_weight en LR, class_weight en RF y scale_pos_weight en XGB."""
    y_train = pd.Series([0] * 30 + [1] * 10)
    spw = compute_scale_pos_weight(y_train)
    assert spw == pytest.approx(3.0)

    lr_pipeline = build_model("logistic_regression", random_state=42)
    assert isinstance(lr_pipeline, Pipeline)
    assert isinstance(lr_pipeline.named_steps["scaler"], StandardScaler)
    assert lr_pipeline.named_steps["classifier"].class_weight == "balanced"

    rf_model = build_model("random_forest", random_state=42)
    assert rf_model.class_weight == "balanced"

    xgb_model = build_model("xgboost", random_state=42, scale_pos_weight=spw)
    assert xgb_model.scale_pos_weight == pytest.approx(3.0)


def test_train_model_logs_params_metrics_tag_and_signature_to_mlflow(
    tmp_path: Path,
) -> None:
    """Verifica entrenamiento desde el store y registro completo en MLflow SQLite."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri, artifact_location = _temp_mlflow_config(tmp_path)
    write_features(_synthetic_feature_table(), version="v1", db_path=db_path)

    result = train_model(
        model="logistic_regression",
        feature_version="v1",
        db_path=db_path,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
    )

    assert set(result.metrics.keys()) == {"roc_auc", "f1", "precision", "recall"}
    for value in result.metrics.values():
        assert 0.0 <= value <= 1.0

    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None

    run = client.get_run(result.run_id)
    assert run.data.tags["feature_version"] == "v1"
    assert run.data.params["model_name"] == "logistic_regression"
    assert run.data.params["class_weight"] == "balanced"
    assert run.data.params["random_state"] == "42"
    assert set(run.data.metrics.keys()) == {"roc_auc", "f1", "precision", "recall"}

    model_info = get_model_info(f"runs:/{result.run_id}/model")
    assert model_info.signature is not None
    assert model_info.signature.inputs is not None
    assert model_info.signature.outputs is not None


def test_train_all_models_logs_three_comparable_runs(tmp_path: Path) -> None:
    """Entrena los tres modelos con el mismo split/semilla y verifica sus runs en MLflow."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri, artifact_location = _temp_mlflow_config(tmp_path)
    write_features(_synthetic_feature_table(n_neg=45, n_pos=15), version="v1", db_path=db_path)

    results = train_all_models(
        feature_version="v1",
        test_size=0.2,
        random_state=42,
        db_path=db_path,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
    )

    assert [r.model_name for r in results] == list(SUPPORTED_MODELS)

    client = MlflowClient(tracking_uri=tracking_uri)
    runs = {r.model_name: client.get_run(r.run_id) for r in results}

    for run in runs.values():
        assert run.data.tags["feature_version"] == "v1"
        assert run.data.params["random_state"] == "42"
        assert run.data.params["test_size"] == "0.2"
        assert run.data.params["n_train"] == "48"
        assert run.data.params["n_test"] == "12"
        assert set(run.data.metrics.keys()) == {"roc_auc", "f1", "precision", "recall"}

    assert runs["logistic_regression"].data.params["class_weight"] == "balanced"
    assert runs["random_forest"].data.params["class_weight"] == "balanced"
    assert float(runs["xgboost"].data.params["scale_pos_weight"]) == pytest.approx(3.0)


def test_train_model_accepts_custom_estimator_instance(tmp_path: Path) -> None:
    """Permite pasar un estimador instanciado directamente como argumento."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri, artifact_location = _temp_mlflow_config(tmp_path)
    write_features(_synthetic_feature_table(), version="v2", db_path=db_path)

    custom_estimator = LogisticRegression(max_iter=200, random_state=42)
    result = train_model(
        model=custom_estimator,
        feature_version="v2",
        db_path=db_path,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
    )

    assert result.model_name == "LogisticRegression"
    assert result.feature_version == "v2"
    assert result.metrics["roc_auc"] > 0.5


def test_train_model_raises_for_unsupported_model_name(tmp_path: Path) -> None:
    """Lanza ValueError si se solicita un nombre de modelo no soportado."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri, artifact_location = _temp_mlflow_config(tmp_path)
    write_features(_synthetic_feature_table(), version="v1", db_path=db_path)

    with pytest.raises(ValueError, match="Modelo no soportado"):
        train_model(
            model="unsupported_model",
            feature_version="v1",
            db_path=db_path,
            tracking_uri=tracking_uri,
            artifact_location=artifact_location,
        )
