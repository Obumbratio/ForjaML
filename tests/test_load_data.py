"""Pruebas unitarias para src.data.load_data."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.load_data import (
    convert_total_charges,
    encode_target,
    handle_missing_values,
    load_and_clean_data,
    load_raw_data,
)


def _sample_raw_df() -> pd.DataFrame:
    """Crea un DataFrame mínimo similar al dataset Telco Customer Churn."""
    return pd.DataFrame(
        {
            "customerID": ["0001", "0002", "0003", "0004"],
            "tenure": [1, 34, 0, 12],
            "MonthlyCharges": [29.85, 56.95, 52.55, 70.00],
            "TotalCharges": ["29.85", "1889.5", " ", None],
            "Churn": ["No", "Yes", "No", None],
        }
    )


def test_load_raw_data_raises_when_missing(tmp_path: Path) -> None:
    """Lanza FileNotFoundError si el archivo CSV no existe."""
    missing_file = tmp_path / "missing.csv"
    with pytest.raises(FileNotFoundError):
        load_raw_data(missing_file)


def test_convert_total_charges_coerces_invalid_values() -> None:
    """Convierte TotalCharges a float y valores vacíos a NaN."""
    df = _sample_raw_df()
    result = convert_total_charges(df)

    assert pd.api.types.is_float_dtype(result["TotalCharges"])
    assert result.loc[0, "TotalCharges"] == pytest.approx(29.85)
    assert pd.isna(result.loc[2, "TotalCharges"])
    assert pd.isna(result.loc[3, "TotalCharges"])


def test_handle_missing_values_drops_null_target_and_fills_total_charges() -> None:
    """Elimina filas sin target y rellena nulos de TotalCharges con 0.0."""
    df = convert_total_charges(_sample_raw_df())
    result = handle_missing_values(df)

    assert len(result) == 3
    assert result["Churn"].isna().sum() == 0
    assert result["TotalCharges"].isna().sum() == 0
    assert result.loc[2, "TotalCharges"] == pytest.approx(0.0)


def test_encode_target_maps_yes_no_to_binary() -> None:
    """Mapea Yes/No (incluso con espacios) a enteros 1/0."""
    df = pd.DataFrame({"Churn": ["No", "Yes", " Yes ", " No "]})
    result = encode_target(df)

    assert pd.api.types.is_integer_dtype(result["Churn"])
    assert result["Churn"].tolist() == [0, 1, 1, 0]


def test_encode_target_raises_on_invalid_values() -> None:
    """Lanza ValueError si existen etiquetas fuera de Yes/No."""
    df = pd.DataFrame({"Churn": ["Yes", "Maybe"]})
    with pytest.raises(ValueError, match="Valores inesperados"):
        encode_target(df)


def test_load_and_clean_data_end_to_end(tmp_path: Path) -> None:
    """Ejecuta el flujo completo de carga y limpieza desde un CSV temporal."""
    csv_path = tmp_path / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
    _sample_raw_df().to_csv(csv_path, index=False)

    result = load_and_clean_data(csv_path)

    assert len(result) == 3
    assert pd.api.types.is_float_dtype(result["TotalCharges"])
    assert result["TotalCharges"].isna().sum() == 0
    assert pd.api.types.is_integer_dtype(result["Churn"])
    assert set(result["Churn"].unique()).issubset({0, 1})
    assert result["Churn"].tolist() == [0, 1, 0]
