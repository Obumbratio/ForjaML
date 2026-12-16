"""Pruebas unitarias para los schemas Pydantic v2 de src.serving.schemas."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import get_args

from pydantic import ValidationError
import pytest

from src.features.build_features import CATEGORICAL_CATEGORIES
from src.serving.schemas import (
    SAMPLE_REQUEST_EXAMPLE,
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)

SAMPLE_JSON_PATH = Path(__file__).resolve().parents[2] / "examples" / "sample_request.json"


def _load_sample_payload() -> dict[str, object]:
    """Carga el payload de ejemplo desde examples/sample_request.json."""
    return json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))


def test_sample_request_json_validates_and_matches_schema_example() -> None:
    """Valida examples/sample_request.json y comprueba sincronía con json_schema_extra."""
    payload = _load_sample_payload()
    assert payload == SAMPLE_REQUEST_EXAMPLE

    request = ChurnPredictionRequest.model_validate(payload)
    assert request.model_dump() == payload


def test_invalid_category_raises_validation_error() -> None:
    """Rechaza valores categóricos fuera del catálogo (p. ej. Contract='Weekly')."""
    payload = _load_sample_payload()
    payload["Contract"] = "Weekly"

    with pytest.raises(ValidationError):
        ChurnPredictionRequest.model_validate(payload)


def test_negative_tenure_raises_validation_error() -> None:
    """Rechaza valores negativos en tenure."""
    payload = _load_sample_payload()
    payload["tenure"] = -1

    with pytest.raises(ValidationError):
        ChurnPredictionRequest.model_validate(payload)


def test_extra_field_raises_validation_error() -> None:
    """Rechaza campos desconocidos gracias a extra='forbid'."""
    payload = _load_sample_payload()
    payload["unexpected_field"] = "invalid"

    with pytest.raises(ValidationError):
        ChurnPredictionRequest.model_validate(payload)


def test_missing_required_field_raises_validation_error() -> None:
    """Rechaza payloads cuando falta un campo obligatorio."""
    payload = _load_sample_payload()
    payload.pop("MonthlyCharges")

    with pytest.raises(ValidationError):
        ChurnPredictionRequest.model_validate(payload)


def test_categorical_literals_match_build_features_catalog() -> None:
    """Verifica que los Literal de ChurnPredictionRequest coincidan con CATEGORICAL_CATEGORIES."""
    for field_name, expected_values in CATEGORICAL_CATEGORIES.items():
        field_info = ChurnPredictionRequest.model_fields[field_name]
        assert get_args(field_info.annotation) == expected_values


def test_response_and_metadata_schemas_validate() -> None:
    """Valida los schemas de respuesta y metadatos del servicio."""
    pred = ChurnPredictionResponse(
        prediction=1,
        label="churn",
        churn_probability=0.82,
        confidence=0.82,
        threshold=0.5,
        model_version="1",
    )
    assert pred.prediction == 1

    health = HealthResponse(status="ok", model_loaded=True)
    assert health.model_loaded is True

    info = ModelInfoResponse(
        model_name="forjaml-churn",
        model_alias="staging",
        model_version="1",
        run_id="abc123",
        feature_count=48,
        threshold=0.5,
        loaded_at=datetime.now(timezone.utc),
    )
    assert info.feature_count == 48
