"""Fixtures compartidas para las pruebas de la API de serving."""

from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import numpy as np
import pytest

from src.config import REGISTERED_MODEL_NAME, STAGING_ALIAS
from src.serving.app import create_app
from src.serving.model_loader import LoadedModel


class FakeModel:
    """Clasificador determinista para tests que devuelve una probabilidad fija por fila."""

    def __init__(self, churn_probability: float = 0.73) -> None:
        self.churn_probability = churn_probability

    def predict_proba(self, X: Any) -> np.ndarray:
        """Devuelve [[1 - p, p]] repetido para cada fila de X."""
        n_rows = len(X)
        row = np.array([1.0 - self.churn_probability, self.churn_probability], dtype=float)
        return np.tile(row, (n_rows, 1))


@pytest.fixture
def fake_loaded_model() -> LoadedModel:
    """Devuelve un LoadedModel sintético con FakeModel y versión 'test-1'."""
    return LoadedModel(
        model=FakeModel(churn_probability=0.73),
        model_name=REGISTERED_MODEL_NAME,
        model_alias=STAGING_ALIAS,
        model_version="test-1",
        run_id="test-run-001",
        loaded_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )


@pytest.fixture
def client(fake_loaded_model: LoadedModel, tmp_path: Path) -> Iterator[TestClient]:
    """Cliente FastAPI con lifespan ejecutado, modelo cargado y log en tmp_path."""
    app = create_app(
        model_loader=lambda: fake_loaded_model,
        prediction_log_path=tmp_path / "predictions.jsonl",
    )
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def client_without_model(tmp_path: Path) -> Iterator[TestClient]:
    """Cliente FastAPI cuyo loader falla en el arranque para probar estado degradado."""

    def _failing_loader() -> LoadedModel:
        raise RuntimeError("Fallo simulado al conectar con el Model Registry")

    app = create_app(
        model_loader=_failing_loader,
        prediction_log_path=tmp_path / "predictions.jsonl",
    )
    with TestClient(app) as test_client:
        yield test_client
