"""Pruebas unitarias para src.models.register usando SQLite y DuckDB temporales."""

from pathlib import Path

from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd

from src.config import REGISTERED_MODEL_NAME, STAGING_ALIAS, sqlite_uri_from_path
from src.features.feature_store import ID_INDEX_NAME, write_features
from src.models.register import load_staging_model, register_best_model
from src.models.train import train_all_models


def _synthetic_feature_table(n_neg: int = 45, n_pos: int = 15) -> pd.DataFrame:
    """Genera un dataset sintético desbalanceado para pruebas de registro e inferencia."""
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


def test_register_best_model_assigns_staging_alias_and_predicts(tmp_path: Path) -> None:
    """Registra el mejor run por ROC-AUC con alias staging y valida predicciones."""
    db_path = tmp_path / "feature_store.duckdb"
    tracking_uri = sqlite_uri_from_path(tmp_path / "mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()

    df = _synthetic_feature_table()
    write_features(df, version="v1", db_path=db_path)

    train_results = train_all_models(
        feature_version="v1",
        db_path=db_path,
        tracking_uri=tracking_uri,
        artifact_location=artifact_location,
    )
    expected_best = max(train_results, key=lambda r: r.metrics["roc_auc"])

    reg_result = register_best_model(tracking_uri=tracking_uri)

    assert reg_result.model_name == REGISTERED_MODEL_NAME
    assert reg_result.alias == STAGING_ALIAS
    assert reg_result.model_uri == f"models:/{REGISTERED_MODEL_NAME}@{STAGING_ALIAS}"
    assert reg_result.roc_auc == expected_best.metrics["roc_auc"]

    client = MlflowClient(tracking_uri=tracking_uri)
    aliased_version = client.get_model_version_by_alias(
        name=REGISTERED_MODEL_NAME,
        alias=STAGING_ALIAS,
    )
    assert str(aliased_version.version) == reg_result.model_version
    assert aliased_version.run_id == reg_result.run_id

    staging_model = load_staging_model(tracking_uri=tracking_uri)
    sample_X = df.drop(columns=["Churn"]).iloc[:5]
    preds = staging_model.predict(sample_X)

    assert len(preds) == 5
    assert set(np.asarray(preds).tolist()).issubset({0, 1})
