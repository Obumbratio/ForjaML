"""Pruebas de endpoints base (/health y /model-info) de src.serving.app."""

from fastapi.testclient import TestClient
import pytest

from src.config import (
    PREDICTION_THRESHOLD_ENV_VAR,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
)
from src.features.build_features import get_expected_feature_columns
from src.serving.app import create_app
from src.serving.model_loader import LoadedModel


def test_health_returns_200_with_loaded_model(client: TestClient) -> None:
    """GET /health devuelve 200 y status='ok' cuando el modelo está cargado."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_health_returns_503_without_model(client_without_model: TestClient) -> None:
    """GET /health devuelve 503 y status='unavailable' cuando falla la carga del modelo."""
    response = client_without_model.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "unavailable", "model_loaded": False}


def test_model_info_returns_metadata_and_version(client: TestClient) -> None:
    """GET /model-info expone la versión 'test-1', conteo de features y umbral por defecto."""
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert body["model_name"] == REGISTERED_MODEL_NAME
    assert body["model_alias"] == STAGING_ALIAS
    assert body["model_version"] == "test-1"
    assert body["run_id"] == "test-run-001"
    assert body["feature_count"] == len(get_expected_feature_columns())
    assert body["threshold"] == pytest.approx(0.5)
    assert body["loaded_at"] is not None


def test_model_info_respects_threshold_env_var(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /model-info refleja cambios en la variable de entorno FORJAML_THRESHOLD."""
    monkeypatch.setenv(PREDICTION_THRESHOLD_ENV_VAR, "0.65")

    response = client.get("/model-info")

    assert response.status_code == 200
    assert response.json()["threshold"] == pytest.approx(0.65)


def test_model_info_returns_503_without_model(client_without_model: TestClient) -> None:
    """GET /model-info devuelve 503 si el modelo no está cargado."""
    response = client_without_model.get("/model-info")

    assert response.status_code == 503


def test_create_app_does_not_invoke_model_loader_until_lifespan(
    fake_loaded_model: LoadedModel,
) -> None:
    """create_app() no debe cargar el modelo al crearse, sino solo al entrar en el lifespan."""
    calls = 0

    def _spy_loader() -> LoadedModel:
        nonlocal calls
        calls += 1
        return fake_loaded_model

    application = create_app(model_loader=_spy_loader)
    assert calls == 0

    with TestClient(application) as test_client:
        assert calls == 1
        assert test_client.get("/health").status_code == 200
