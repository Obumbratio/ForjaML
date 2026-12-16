"""Pruebas para CORS, request logging middleware y manejo uniforme de errores."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
import pytest

from src.config import REGISTERED_MODEL_NAME, STAGING_ALIAS
from src.serving.app import create_app
from src.serving.middleware import PROCESS_TIME_HEADER, REQUEST_ID_HEADER
from src.serving.model_loader import LoadedModel

SAMPLE_JSON_PATH = Path(__file__).resolve().parents[2] / "examples" / "sample_request.json"


def _sample_payload() -> dict[str, object]:
    """Carga el cliente de ejemplo desde examples/sample_request.json."""
    return json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))


class ExplodingModel:
    """FakeModel que lanza una excepción interna al invocar predict_proba."""

    def predict_proba(self, X: Any) -> Any:
        """Simula un fallo inesperado durante la inferencia."""
        raise RuntimeError("Fallo interno secreto de inferencia")


def test_every_response_includes_request_id_and_process_time_headers(
    client: TestClient,
) -> None:
    """Toda respuesta incluye X-Request-ID y X-Process-Time-Ms numéricos."""
    for response in (
        client.get("/health"),
        client.get("/model-info"),
        client.post("/predict", json=_sample_payload()),
    ):
        assert response.status_code == 200
        assert response.headers.get(REQUEST_ID_HEADER)
        process_time = float(response.headers[PROCESS_TIME_HEADER])
        assert process_time >= 0.0


def test_custom_request_id_is_echoed_and_written_to_prediction_log(
    fake_loaded_model: LoadedModel,
    tmp_path: Path,
) -> None:
    """X-Request-ID: abc-123 se devuelve igual en el header y se guarda en predictions.jsonl."""
    log_path = tmp_path / "predictions.jsonl"
    app = create_app(
        model_loader=lambda: fake_loaded_model,
        prediction_log_path=log_path,
    )

    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json=_sample_payload(),
            headers={REQUEST_ID_HEADER: "abc-123"},
        )

    assert response.status_code == 200
    assert response.headers[REQUEST_ID_HEADER] == "abc-123"
    assert PROCESS_TIME_HEADER in response.headers

    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["request_id"] == "abc-123"


def test_cors_preflight_allows_configured_origin_and_blocks_unknown_origin(
    client: TestClient,
) -> None:
    """OPTIONS desde origen permitido devuelve Access-Control-Allow-Origin; desde otro, no."""
    allowed_response = client.options(
        "/predict",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed_response.status_code == 200
    assert allowed_response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert allowed_response.headers.get("access-control-allow-credentials") is None

    blocked_response = client.options(
        "/predict",
        headers={
            "Origin": "https://untrusted.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert blocked_response.headers.get("access-control-allow-origin") is None


def test_validation_error_422_has_uniform_format_with_request_id(
    client: TestClient,
) -> None:
    """Errores 422 devuelven formato uniforme con error, detail y request_id."""
    invalid_payload = _sample_payload()
    invalid_payload["Contract"] = "Weekly"

    response = client.post(
        "/predict",
        json=invalid_payload,
        headers={REQUEST_ID_HEADER: "req-422"},
    )

    assert response.status_code == 422
    assert response.headers[REQUEST_ID_HEADER] == "req-422"
    assert PROCESS_TIME_HEADER in response.headers

    body = response.json()
    assert body["error"] == "validation_error"
    assert isinstance(body["detail"], list)
    assert len(body["detail"]) >= 1
    assert body["request_id"] == "req-422"


def test_http_exception_has_uniform_format_with_request_id(
    client_without_model: TestClient,
) -> None:
    """HTTPException (503 en /model-info) usa el formato uniforme con request_id."""
    response = client_without_model.get(
        "/model-info",
        headers={REQUEST_ID_HEADER: "req-503"},
    )

    assert response.status_code == 503
    body = response.json()
    assert body["error"] == "service_unavailable"
    assert body["request_id"] == "req-503"
    assert "detail" in body


def test_unhandled_exception_returns_500_internal_error_without_traceback(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Un fallo en predict_proba devuelve 500 internal_error sin traceback y lo loggea."""
    exploding_loaded = LoadedModel(
        model=ExplodingModel(),
        model_name=REGISTERED_MODEL_NAME,
        model_alias=STAGING_ALIAS,
        model_version="test-boom",
        run_id="run-boom",
        loaded_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
    )
    app = create_app(
        model_loader=lambda: exploding_loaded,
        prediction_log_path=tmp_path / "predictions.jsonl",
    )

    with caplog.at_level(logging.ERROR, logger="src.serving.middleware"):
        with TestClient(app, raise_server_exceptions=False) as client:
            response = client.post(
                "/predict",
                json=_sample_payload(),
                headers={REQUEST_ID_HEADER: "req-500"},
            )

    assert response.status_code == 500
    assert response.headers[REQUEST_ID_HEADER] == "req-500"
    assert PROCESS_TIME_HEADER in response.headers
    assert response.json() == {
        "error": "internal_error",
        "request_id": "req-500",
    }
    assert "Traceback" not in response.text
    assert "Fallo interno secreto" not in response.text
    assert "Fallo interno secreto" in caplog.text
