"""Pruebas unitarias offline para scripts.publish_model con MLflow SQLite y GCS falso."""

import json
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression

from scripts.publish_model import publish_model
from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    configure_mlflow,
    sqlite_uri_from_path,
)


class FakeBlob:
    """Simula un blob de google.cloud.storage registrando subidas y borrados."""

    def __init__(self, bucket: "FakeBucket", name: str) -> None:
        self.bucket = bucket
        self.name = name

    def upload_from_filename(
        self,
        filename: str,
        content_type: str | None = None,
    ) -> None:
        """Guarda en memoria el contenido del archivo subido."""
        self.bucket.uploaded[self.name] = Path(filename).read_bytes()
        self.bucket.content_types[self.name] = content_type

    def delete(self) -> None:
        """Registra la eliminación de un blob existente."""
        self.bucket.deleted.append(self.name)
        self.bucket.existing_blobs.pop(self.name, None)


class FakeBucket:
    """Simula un bucket GCS con blobs previos, listado y registro de escrituras."""

    def __init__(self, name: str, existing_blob_names: list[str] | None = None) -> None:
        self.name = name
        self.existing_blobs: dict[str, FakeBlob] = {
            blob_name: FakeBlob(self, blob_name) for blob_name in (existing_blob_names or [])
        }
        self.uploaded: dict[str, bytes] = {}
        self.content_types: dict[str, str | None] = {}
        self.deleted: list[str] = []

    def list_blobs(self, prefix: str = "") -> list[FakeBlob]:
        """Devuelve los blobs existentes cuyo nombre comienza con prefix."""
        return [
            blob for blob_name, blob in self.existing_blobs.items() if blob_name.startswith(prefix)
        ]

    def blob(self, blob_name: str) -> FakeBlob:
        """Devuelve un FakeBlob asociado al bucket."""
        return FakeBlob(self, blob_name)


class FakeStorageClient:
    """Simula google.cloud.storage.Client sin realizar llamadas de red."""

    def __init__(self, existing_blob_names: list[str] | None = None) -> None:
        self.buckets: dict[str, FakeBucket] = {}
        self._existing_blob_names = existing_blob_names or []

    def bucket(self, bucket_name: str) -> FakeBucket:
        """Crea o devuelve el FakeBucket solicitado."""
        if bucket_name not in self.buckets:
            self.buckets[bucket_name] = FakeBucket(bucket_name, self._existing_blob_names)
        return self.buckets[bucket_name]


@pytest.fixture
def temp_mlflow_registry(tmp_path: Path) -> dict[str, str]:
    """Crea un registry SQLite temporal con un LogisticRegression bajo @staging."""
    tracking_uri = sqlite_uri_from_path(tmp_path / "mlflow.db")
    artifact_location = (tmp_path / "artifacts").resolve().as_uri()
    configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=MLFLOW_EXPERIMENT_NAME,
        artifact_location=artifact_location,
    )

    rng = np.random.default_rng(42)
    y = pd.Series([0] * 15 + [1] * 15, name="Churn")
    X = pd.DataFrame(
        {
            "tenure": np.where(y == 0, rng.uniform(20, 60, 30), rng.uniform(1, 10, 30)),
            "MonthlyCharges": np.where(y == 0, rng.uniform(20, 50, 30), rng.uniform(70, 110, 30)),
        }
    )
    clf = LogisticRegression(max_iter=200, random_state=42)
    clf.fit(X, y)

    with mlflow.start_run(run_name="publish-test") as run:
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
    }


def test_publish_model_cleans_prefix_and_uploads_artifacts_and_metadata(
    temp_mlflow_registry: dict[str, str],
) -> None:
    """Borra blobs antiguos, sube artefactos con '/' y escribe model_meta.json correcto."""
    prefix = "models/forjaml-churn/current"
    stale_blobs = [
        f"{prefix}/model/old_model.pkl",
        f"{prefix}/model_meta.json",
        "models/other-model/keep.txt",
    ]
    fake_client = FakeStorageClient(existing_blob_names=stale_blobs)

    result = publish_model(
        bucket="forjaml-models-test",
        model_name=REGISTERED_MODEL_NAME,
        alias=STAGING_ALIAS,
        tracking_uri=temp_mlflow_registry["tracking_uri"],
        prefix=prefix,
        dry_run=False,
        storage_client=fake_client,
    )

    assert result.gcs_uri == f"gs://forjaml-models-test/{prefix}"
    assert result.model_version == temp_mlflow_registry["version"]
    assert result.run_id == temp_mlflow_registry["run_id"]
    assert result.file_count >= 2
    assert result.total_bytes > 0
    assert result.dry_run is False

    bucket = fake_client.buckets["forjaml-models-test"]
    assert set(bucket.deleted) == {f"{prefix}/model/old_model.pkl", f"{prefix}/model_meta.json"}
    assert "models/other-model/keep.txt" in bucket.existing_blobs

    # Todos los nombres de blob usan '/' (sin backslashes de Windows)
    assert all("\\" not in blob_name for blob_name in bucket.uploaded)
    assert f"{prefix}/model/MLmodel" in bucket.uploaded
    assert f"{prefix}/model_meta.json" in bucket.uploaded
    assert bucket.content_types[f"{prefix}/model_meta.json"] == "application/json"

    meta = json.loads(bucket.uploaded[f"{prefix}/model_meta.json"].decode("utf-8"))
    assert meta["model_name"] == REGISTERED_MODEL_NAME
    assert meta["model_alias"] == STAGING_ALIAS
    assert meta["model_version"] == temp_mlflow_registry["version"]
    assert meta["run_id"] == temp_mlflow_registry["run_id"]
    assert meta["source_tracking_uri"] == temp_mlflow_registry["tracking_uri"]
    assert datetime.fromisoformat(meta["published_at"]).tzinfo is not None


def test_publish_model_dry_run_does_not_touch_storage_client(
    temp_mlflow_registry: dict[str, str],
) -> None:
    """En modo --dry-run descarga y calcula el resumen sin borrar ni subir a GCS."""
    fake_client = FakeStorageClient(existing_blob_names=["models/forjaml-churn/current/old.pkl"])

    result = publish_model(
        bucket="forjaml-models-test",
        tracking_uri=temp_mlflow_registry["tracking_uri"],
        dry_run=True,
        storage_client=fake_client,
    )

    assert result.dry_run is True
    assert result.file_count >= 2
    assert result.total_bytes > 0
    assert fake_client.buckets == {}


def test_publish_model_rejects_gs_prefix_in_bucket_name() -> None:
    """Rechaza nombres de bucket que incluyan el prefijo gs://."""
    with pytest.raises(ValueError, match="sin el prefijo 'gs://'"):
        publish_model(bucket="gs://forjaml-models-test", dry_run=True)
