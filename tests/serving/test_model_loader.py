"""Pruebas unitarias para src.serving.model_loader sobre MLflow SQLite temporal."""

from datetime import timezone
import logging
from pathlib import Path

import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    configure_mlflow,
    sqlite_uri_from_path,
)
from src.serving.model_loader import (
    MLFLOW_TRACKING_URI_ENV_VAR,
    load_model_from_registry,
)


def _synthetic_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Genera un dataset sintético mínimo para entrenar LogisticRegression rápido."""
    rng = np.random.default_rng(42)
    y = pd.Series([0] * 15 + [1] * 15, name="Churn")
    X = pd.DataFrame(
        {
            "tenure": np.where(y == 0, rng.uniform(20, 60, 30), rng.uniform(1, 10, 30)),
            "MonthlyCharges": np.where(y == 0, rng.uniform(20, 50, 30), rng.uniform(70, 110, 30)),
        }
    )
    return X, y


@pytest.fixture
def staging_registry(tmp_path: Path) -> dict[str, object]:
    """Crea una base SQLite temporal con un LogisticRegression registrado bajo @staging."""
    tracking_uri = sqlite_uri_from_path(tmp_path / "mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()
    configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
        artifact_location=artifact_location,
    )

    X, y = _synthetic_training_data()
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X, y)

    with mlflow.start_run(run_name="test-lr") as run:
        signature = infer_signature(X, clf.predict(X))
        mlflow.sklearn.log_model(
            sk_model=clf,
            name="model",
            signature=signature,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        run_id = run.info.run_id

    mv = mlflow.register_model(model_uri=f"runs:/{run_id}/model", name=REGISTERED_MODEL_NAME)
    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(
        name=REGISTERED_MODEL_NAME,
        alias=STAGING_ALIAS,
        version=str(mv.version),
    )

    return {
        "tracking_uri": tracking_uri,
        "run_id": run_id,
        "version": str(mv.version),
        "sample_X": X.iloc[:3],
    }


def test_load_model_from_registry_uses_env_var_and_returns_probabilistic_model(
    staging_registry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Carga el modelo @staging usando MLFLOW_TRACKING_URI y valida metadatos y predict_proba."""
    monkeypatch.setenv(MLFLOW_TRACKING_URI_ENV_VAR, str(staging_registry["tracking_uri"]))

    with caplog.at_level(logging.INFO, logger="src.serving.model_loader"):
        loaded = load_model_from_registry()

    assert loaded.model_name == REGISTERED_MODEL_NAME
    assert loaded.model_alias == STAGING_ALIAS
    assert loaded.model_version == staging_registry["version"]
    assert loaded.run_id == staging_registry["run_id"]
    assert loaded.loaded_at.tzinfo == timezone.utc
    assert callable(getattr(loaded.model, "predict_proba", None))

    probas = loaded.model.predict_proba(staging_registry["sample_X"])
    assert probas.shape == (3, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert f"version={staging_registry['version']}" in caplog.text


def test_load_model_from_registry_raises_clear_error_when_alias_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lanza LookupError claro cuando el alias solicitado no existe en el registry."""
    tracking_uri = sqlite_uri_from_path(tmp_path / "empty_mlflow.db")
    monkeypatch.setenv(MLFLOW_TRACKING_URI_ENV_VAR, tracking_uri)

    with pytest.raises(LookupError, match=f"@{STAGING_ALIAS}"):
        load_model_from_registry()


def test_load_model_from_registry_raises_when_model_lacks_predict_proba(
    staging_registry: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lanza TypeError claro si el artefacto cargado no implementa predict_proba."""
    monkeypatch.setenv(MLFLOW_TRACKING_URI_ENV_VAR, str(staging_registry["tracking_uri"]))
    monkeypatch.setattr(mlflow.sklearn, "load_model", lambda _uri: object())

    with pytest.raises(TypeError, match="predict_proba"):
        load_model_from_registry()
