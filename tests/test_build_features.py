"""Pruebas unitarias para src.features.build_features."""

from pathlib import Path

import pandas as pd
import pytest

from src.features.build_features import (
    ID_COLUMN,
    ID_INDEX_NAME,
    build_features,
    get_expected_feature_columns,
    main,
)


def _sample_clean_df(include_target: bool = True) -> pd.DataFrame:
    """Crea un DataFrame limpio mínimo compatible con Telco Customer Churn."""
    data: dict[str, list[object]] = {
        "customerID": ["0001-A", "0002-B", "0003-C"],
        "gender": ["Female", "Male", "Female"],
        "SeniorCitizen": [0, 1, 0],
        "Partner": ["Yes", "No", "No"],
        "Dependents": ["No", "No", "Yes"],
        "tenure": [1, 10, 0],
        "PhoneService": ["No", "Yes", "Yes"],
        "MultipleLines": ["No phone service", "Yes", "No"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "Yes", "No internet service"],
        "OnlineBackup": ["Yes", "No", "No internet service"],
        "DeviceProtection": ["No", "Yes", "No internet service"],
        "TechSupport": ["No", "No", "No internet service"],
        "StreamingTV": ["No", "Yes", "No internet service"],
        "StreamingMovies": ["No", "No", "No internet service"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["Yes", "No", "No"],
        "PaymentMethod": [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
        ],
        "MonthlyCharges": [30.0, 100.0, 20.0],
        "TotalCharges": [30.0, 950.0, 0.0],
    }
    if include_target:
        data["Churn"] = [0, 1, 0]
    return pd.DataFrame(data)


def test_build_features_has_no_nulls_and_moves_customer_id_to_index() -> None:
    """Verifica que no haya nulos y que customerID pase al índice 'id'."""
    df = _sample_clean_df(include_target=True)
    result = build_features(df)

    assert result.isna().sum().sum() == 0
    assert ID_COLUMN not in result.columns
    assert result.index.name == ID_INDEX_NAME
    assert result.index.tolist() == ["0001-A", "0002-B", "0003-C"]


def test_build_features_columns_are_stable_between_train_and_inference() -> None:
    """Garantiza columnas idénticas aunque el lote de inferencia tenga una sola fila."""
    train_df = _sample_clean_df(include_target=True)
    inference_single_row = _sample_clean_df(include_target=False).iloc[[0]].copy()

    train_features = build_features(train_df)
    inference_features = build_features(inference_single_row)

    expected = get_expected_feature_columns()
    assert train_features.drop(columns=["Churn"]).columns.tolist() == expected
    assert inference_features.columns.tolist() == expected
    assert "Churn" not in inference_features.columns


def test_build_features_is_deterministic_and_numeric() -> None:
    """Verifica determinismo y que todas las columnas sean numéricas para scikit-learn."""
    df = _sample_clean_df(include_target=False)
    first = build_features(df)
    second = build_features(df)

    pd.testing.assert_frame_equal(first, second)
    assert all(pd.api.types.is_numeric_dtype(first[col]) for col in first.columns)


def test_business_features_values() -> None:
    """Comprueba el cálculo correcto de las features de negocio creadas."""
    df = _sample_clean_df(include_target=False)
    result = build_features(df)

    # Fila 0: tenure=1, TotalCharges=30 -> avg=30; servicios: Internet(DSL)+OnlineBackup=2
    assert result.loc["0001-A", "avg_charge_per_tenure"] == pytest.approx(30.0)
    assert result.loc["0001-A", "num_services"] == pytest.approx(2.0)
    assert result.loc["0001-A", "charge_per_service"] == pytest.approx(30.0 / 3.0)

    # Fila 1: tenure=10, TotalCharges=950 -> avg=95; servicios: Phone+Multi+Fiber+Sec+Dev+TV=6
    assert result.loc["0002-B", "avg_charge_per_tenure"] == pytest.approx(95.0)
    assert result.loc["0002-B", "num_services"] == pytest.approx(6.0)
    assert result.loc["0002-B", "charge_per_service"] == pytest.approx(100.0 / 7.0)

    # Fila 2: tenure=0 -> avg usa MonthlyCharges=20; servicios: Phone=1
    assert result.loc["0003-C", "avg_charge_per_tenure"] == pytest.approx(20.0)
    assert result.loc["0003-C", "num_services"] == pytest.approx(1.0)
    assert result.loc["0003-C", "charge_per_service"] == pytest.approx(20.0 / 2.0)


def test_main_writes_parquet_file(tmp_path: Path) -> None:
    """Verifica que main lea CSV crudo y guarde features.parquet sin nulos."""
    raw_df = _sample_clean_df(include_target=False)
    raw_df["TotalCharges"] = ["30.0", "950.0", " "]
    raw_df["Churn"] = ["No", "Yes", "No"]

    raw_csv = tmp_path / "raw.csv"
    output_parquet = tmp_path / "processed" / "features.parquet"
    raw_df.to_csv(raw_csv, index=False)

    saved_path = main(raw_path=raw_csv, output_path=output_parquet, db_path=None)

    assert saved_path == output_parquet
    assert output_parquet.exists()

    loaded = pd.read_parquet(output_parquet)
    assert loaded.isna().sum().sum() == 0
    assert loaded.index.name == ID_INDEX_NAME
    assert loaded.drop(columns=["Churn"]).columns.tolist() == get_expected_feature_columns()
