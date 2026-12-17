"""Pruebas unitarias para src.serving.prediction_log y su integración con POST /predict."""

import json
import logging
from datetime import datetime
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from src.config import PREDICTION_LOG_ENV_VAR
from src.serving.app import create_app
from src.serving.model_loader import LoadedModel

SAMPLE_JSON_PATH = Path(__file__).resolve().parents[2] / "examples" / "sample_request.json"


def _sample_payload() -> dict[str, object]:
    """Carga el payload de ejemplo desde examples/sample_request.json."""
    return json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))


def test_three_predictions_write_three_valid_jsonl_records(
    fake_loaded_model: LoadedModel,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tres llamadas a /predict escriben 3 líneas JSON completas con latency_ms > 0."""
    log_path = tmp_path / "nested_logs" / "predictions.jsonl"
    monkeypatch.setenv(PREDICTION_LOG_ENV_VAR, str(log_path))

    app = create_app(model_loader=lambda: fake_loaded_model)
    payload = _sample_payload()

    with TestClient(app) as client:
        for _ in range(3):
            response = client.post("/predict", json=payload)
            assert response.status_code == 200

    assert log_path.exists()
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3

    expected_keys = {
        "request_id",
        "timestamp",
        "model_version",
        "input",
        "output",
        "latency_ms",
    }
    expected_output_keys = {
        "prediction",
        "churn_probability",
        "confidence",
        "threshold",
    }

    request_ids: set[str] = set()
    for line in lines:
        record = json.loads(line)
        assert set(record.keys()) == expected_keys
        UUID(record["request_id"])
        request_ids.add(record["request_id"])

        parsed_ts = datetime.fromisoformat(record["timestamp"])
        assert parsed_ts.tzinfo is not None

        assert record["model_version"] == "test-1"
        assert record["input"] == payload
        assert set(record["output"].keys()) == expected_output_keys
        assert record["output"] == {
            "prediction": 1,
            "churn_probability": 0.73,
            "confidence": 0.73,
            "threshold": 0.5,
        }
        assert record["latency_ms"] > 0

    assert len(request_ids) == 3


def test_invalid_request_422_is_not_written_to_prediction_log(
    fake_loaded_model: LoadedModel,
    tmp_path: Path,
) -> None:
    """Un request rechazado con 422 no genera ningún registro en predictions.jsonl."""
    log_path = tmp_path / "predictions.jsonl"
    app = create_app(
        model_loader=lambda: fake_loaded_model,
        prediction_log_path=log_path,
    )

    invalid_payload = _sample_payload()
    invalid_payload["Contract"] = "Weekly"

    with TestClient(app) as client:
        response = client.post("/predict", json=invalid_payload)
        assert response.status_code == 422

    assert not log_path.exists()


def test_unwritable_log_path_still_returns_200_and_logs_warning(
    fake_loaded_model: LoadedModel,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Si la ruta del log no es escribible, /predict sigue devolviendo 200 y emite warning."""
    # Un directorio existente usado como archivo falla con OSError en Windows y Linux.
    unwritable_path = tmp_path / "is_a_directory"
    unwritable_path.mkdir()

    app = create_app(
        model_loader=lambda: fake_loaded_model,
        prediction_log_path=unwritable_path,
    )

    with caplog.at_level(logging.WARNING, logger="src.serving.prediction_log"):
        with TestClient(app) as client:
            response = client.post("/predict", json=_sample_payload())

    assert response.status_code == 200
    assert response.json()["prediction"] == 1
    assert "No se pudo escribir el registro de predicción" in caplog.text
