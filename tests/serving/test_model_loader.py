"""Pruebas unitarias para src.serving.model_loader sobre MLflow SQLite temporal."""

import json
import logging
from datetime import UTC
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MODEL_URI_ENV_VAR,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    configure_mlflow,
    sqlite_uri_from_path,
)
from src.serving import model_loader as model_loader_module
from src.serving.model_loader import (
    MLFLOW_TRACKING_URI_ENV_VAR,
    _extract_sqlite_db_path,
    load_model,
    load_model_from_registry,
    load_model_from_uri,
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
    assert loaded.loaded_at.tzinfo == UTC
    assert callable(getattr(loaded.model, "predict_proba", None))

    probas = loaded.model.predict_proba(staging_registry["sample_X"])
    assert probas.shape == (3, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert f"version={staging_registry['version']}" in caplog.text


def test_load_model_from_registry_raises_file_not_found_for_missing_sqlite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Si la base SQLite no existe, falla rápido con FileNotFoundError y no crea el archivo."""
    missing_db = tmp_path / "no_existe.db"
    tracking_uri = sqlite_uri_from_path(missing_db)
    monkeypatch.setenv(MLFLOW_TRACKING_URI_ENV_VAR, tracking_uri)

    with pytest.raises(FileNotFoundError, match="No existe la base de MLflow"):
        load_model_from_registry()

    assert not missing_db.exists()


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("sqlite:///mlflow.db", Path("mlflow.db")),
        ("sqlite:///C:/Users/Uriel/mlflow.db", Path("C:/Users/Uriel/mlflow.db")),
        ("sqlite:////app/mlflow.db", Path("/app/mlflow.db")),
        ("sqlite:///:memory:", None),
        ("http://localhost:5000", None),
    ],
)
def test_extract_sqlite_db_path_handles_relative_windows_and_linux_uris(
    uri: str,
    expected: Path | None,
) -> None:
    """Extrae correctamente rutas relativas, absolutas de Windows y absolutas de Linux."""
    assert _extract_sqlite_db_path(uri) == expected


def test_load_model_from_registry_raises_clear_error_when_alias_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lanza LookupError claro cuando el alias solicitado no existe en el registry."""
    tracking_uri = sqlite_uri_from_path(tmp_path / "empty_mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()
    configure_mlflow(tracking_uri=tracking_uri, artifact_location=artifact_location)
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


@pytest.fixture
def local_uri_bundle(tmp_path: Path) -> dict[str, object]:
    """Guarda un LogisticRegression pequeño en tmp_path/current/model con model_meta.json."""
    X, y = _synthetic_training_data()
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X, y)

    bundle_dir = tmp_path / "current"
    model_dir = bundle_dir / "model"
    signature = infer_signature(X, clf.predict(X))
    mlflow.sklearn.save_model(
        sk_model=clf,
        path=str(model_dir),
        signature=signature,
        serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
    )

    meta = {
        "model_name": REGISTERED_MODEL_NAME,
        "model_alias": STAGING_ALIAS,
        "model_version": "7",
        "run_id": "run-gcs-123",
        "published_at": "2026-12-17T00:00:00+00:00",
    }
    meta_path = bundle_dir / "model_meta.json"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    return {
        "bundle_dir": bundle_dir,
        "meta_path": meta_path,
        "meta": meta,
        "sample_X": X.iloc[:3],
    }


def test_load_model_from_uri_reads_metadata_and_predicts(
    local_uri_bundle: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """load_model_from_uri carga versión y run_id desde model_meta.json y predict_proba funciona."""
    bundle_dir = Path(local_uri_bundle["bundle_dir"])  # type: ignore[arg-type]

    with caplog.at_level(logging.INFO, logger="src.serving.model_loader"):
        loaded = load_model_from_uri(str(bundle_dir))

    assert loaded.model_name == REGISTERED_MODEL_NAME
    assert loaded.model_alias == STAGING_ALIAS
    assert loaded.model_version == "7"
    assert loaded.run_id == "run-gcs-123"
    assert loaded.loaded_at.tzinfo == UTC

    probas = loaded.model.predict_proba(local_uri_bundle["sample_X"])
    assert probas.shape == (3, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert "version=7" in caplog.text


def test_load_model_from_uri_uses_defaults_when_meta_missing(
    local_uri_bundle: dict[str, object],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Sin model_meta.json usa valores por defecto y emite un warning."""
    bundle_dir = Path(local_uri_bundle["bundle_dir"])  # type: ignore[arg-type]
    meta_path = Path(local_uri_bundle["meta_path"])  # type: ignore[arg-type]
    meta_path.unlink()

    with caplog.at_level(logging.WARNING, logger="src.serving.model_loader"):
        loaded = load_model_from_uri(str(bundle_dir))

    assert loaded.model_name == REGISTERED_MODEL_NAME
    assert loaded.model_alias == "uri"
    assert loaded.model_version == "unknown"
    assert loaded.run_id is None
    assert "model_meta.json" in caplog.text


def test_load_model_uses_uri_when_env_var_is_set_without_calling_registry(
    local_uri_bundle: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Con FORJAML_MODEL_URI definida, load_model() usa la URI y no invoca el registry."""
    bundle_dir = Path(local_uri_bundle["bundle_dir"])  # type: ignore[arg-type]
    monkeypatch.setenv(MODEL_URI_ENV_VAR, str(bundle_dir))

    def _fail_if_called(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("load_model_from_registry no debe llamarse con FORJAML_MODEL_URI")

    monkeypatch.setattr(model_loader_module, "load_model_from_registry", _fail_if_called)

    loaded = load_model()
    assert loaded.model_version == "7"
    assert loaded.run_id == "run-gcs-123"


def test_load_model_falls_back_to_registry_when_env_var_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Sin FORJAML_MODEL_URI, load_model() delega a load_model_from_registry()."""
    monkeypatch.delenv(MODEL_URI_ENV_VAR, raising=False)
    sentinel = object()
    called = False

    def _fake_registry_loader() -> object:
        nonlocal called
        called = True
        return sentinel

    monkeypatch.setattr(model_loader_module, "load_model_from_registry", _fake_registry_loader)

    result = load_model()
    assert called is True
    assert result is sentinel
