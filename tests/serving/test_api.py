"""Pruebas de endpoints de la API (/health, /model-info y /predict) sin tocar mlflow.db."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from src.config import (
    PREDICTION_THRESHOLD_ENV_VAR,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
)
from src.features.build_features import get_expected_feature_columns
from src.serving.app import create_app
from src.serving.model_loader import LoadedModel

SAMPLE_JSON_PATH = Path(__file__).resolve().parents[2] / "examples" / "sample_request.json"


def _sample_payload() -> dict[str, object]:
    """Carga el cliente de ejemplo desde examples/sample_request.json."""
    return json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))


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


def test_predict_returns_200_with_expected_response(client: TestClient) -> None:
    """POST /predict con ejemplo válido y FakeModel(0.73) devuelve prediction=1 y label='churn'."""
    response = client.post("/predict", json=_sample_payload())

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 1,
        "label": "churn",
        "churn_probability": 0.73,
        "confidence": 0.73,
        "threshold": 0.5,
        "model_version": "test-1",
    }


def test_predict_respects_higher_threshold_and_keeps_confidence(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Con FORJAML_THRESHOLD=0.8 devuelve prediction=0, label='no_churn' y confidence=0.73."""
    monkeypatch.setenv(PREDICTION_THRESHOLD_ENV_VAR, "0.8")

    response = client.post("/predict", json=_sample_payload())

    assert response.status_code == 200
    assert response.json() == {
        "prediction": 0,
        "label": "no_churn",
        "churn_probability": 0.73,
        "confidence": 0.73,
        "threshold": 0.8,
        "model_version": "test-1",
    }


def test_predict_returns_422_for_invalid_category(client: TestClient) -> None:
    """POST /predict con categoría inválida (Contract='Weekly') devuelve HTTP 422."""
    payload = _sample_payload()
    payload["Contract"] = "Weekly"

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_422_for_missing_field(client: TestClient) -> None:
    """POST /predict con un campo obligatorio faltante devuelve HTTP 422."""
    payload = _sample_payload()
    payload.pop("tenure")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_returns_422_for_empty_body(client: TestClient) -> None:
    """POST /predict con body vacío devuelve HTTP 422."""
    response = client.post("/predict", json={})

    assert response.status_code == 422


def test_predict_returns_503_without_model(client_without_model: TestClient) -> None:
    """POST /predict devuelve HTTP 503 si no hay modelo cargado."""
    response = client_without_model.post("/predict", json=_sample_payload())

    assert response.status_code == 503
