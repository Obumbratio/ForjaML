"""Pruebas unitarias para src.serving.preprocess."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.features.build_features import get_expected_feature_columns
from src.serving.preprocess import SYNTHETIC_CUSTOMER_ID, request_to_features
from src.serving.schemas import ChurnPredictionRequest

SAMPLE_JSON_PATH = Path(__file__).resolve().parents[2] / "examples" / "sample_request.json"


def _load_sample_request() -> ChurnPredictionRequest:
    """Carga y valida el cliente de ejemplo desde examples/sample_request.json."""
    payload = json.loads(SAMPLE_JSON_PATH.read_text(encoding="utf-8"))
    return ChurnPredictionRequest.model_validate(payload)


def test_request_to_features_returns_single_row_with_exact_columns_and_no_nans() -> None:
    """Devuelve 1 fila sin nulos y con exactamente get_expected_feature_columns()."""
    req = _load_sample_request()
    features = request_to_features(req)

    assert len(features) == 1
    assert features.index.tolist() == [SYNTHETIC_CUSTOMER_ID]
    assert features.columns.tolist() == get_expected_feature_columns()
    assert "Churn" not in features.columns
    assert features.isna().sum().sum() == 0


def test_request_to_features_business_features_match_hand_calculation() -> None:
    """Comprueba avg_charge_per_tenure, num_services y charge_per_service del ejemplo."""
    req = _load_sample_request()
    features = request_to_features(req)

    # Cliente 7590-VHVEG: tenure=1, MonthlyCharges=29.85, TotalCharges=29.85
    # Servicios activos: InternetService='DSL' (1) + OnlineBackup='Yes' (1) => num_services=2
    # charge_per_service = 29.85 / (2 + 1) = 9.95
    assert features.loc[SYNTHETIC_CUSTOMER_ID, "avg_charge_per_tenure"] == pytest.approx(29.85)
    assert features.loc[SYNTHETIC_CUSTOMER_ID, "num_services"] == pytest.approx(2.0)
    assert features.loc[SYNTHETIC_CUSTOMER_ID, "charge_per_service"] == pytest.approx(9.95)


def test_request_to_features_handles_zero_tenure_without_division_by_zero() -> None:
    """Con tenure=0 no produce NaN ni infinitos y usa MonthlyCharges como gasto medio."""
    req = _load_sample_request().model_copy(update={"tenure": 0, "TotalCharges": 0.0})
    features = request_to_features(req)

    assert features.isna().sum().sum() == 0
    assert np.isfinite(features.to_numpy(dtype=float)).all()
    assert features.loc[SYNTHETIC_CUSTOMER_ID, "avg_charge_per_tenure"] == pytest.approx(
        req.MonthlyCharges
    )
