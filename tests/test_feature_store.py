"""Pruebas unitarias para src.features.feature_store usando una base DuckDB temporal."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.features.build_features import main as build_features_main
from src.features.feature_store import (
    FEATURES_TABLE,
    ID_INDEX_NAME,
    list_versions,
    read_features,
    write_features,
)


def _sample_features_df() -> pd.DataFrame:
    """Crea un DataFrame de features mínimo con índice id."""
    return pd.DataFrame(
        {
            "tenure": [1.0, 12.0, 24.0],
            "MonthlyCharges": [29.85, 56.95, 89.10],
            "num_services": [2.0, 4.0, 6.0],
            "Churn": [0, 1, 0],
        },
        index=pd.Index(["0001-A", "0002-B", "0003-C"], name=ID_INDEX_NAME),
    )


def _sample_raw_csv(tmp_path: Path) -> Path:
    """Escribe un CSV crudo mínimo compatible con Telco Customer Churn."""
    raw_df = pd.DataFrame(
        {
            "customerID": ["0001-A", "0002-B"],
            "gender": ["Female", "Male"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [2, 10],
            "PhoneService": ["Yes", "Yes"],
            "MultipleLines": ["No", "Yes"],
            "InternetService": ["DSL", "Fiber optic"],
            "OnlineSecurity": ["Yes", "No"],
            "OnlineBackup": ["No", "Yes"],
            "DeviceProtection": ["No", "No"],
            "TechSupport": ["No", "No"],
            "StreamingTV": ["No", "Yes"],
            "StreamingMovies": ["No", "No"],
            "Contract": ["Month-to-month", "One year"],
            "PaperlessBilling": ["Yes", "No"],
            "PaymentMethod": ["Electronic check", "Mailed check"],
            "MonthlyCharges": [55.0, 95.0],
            "TotalCharges": ["110.0", "950.0"],
            "Churn": ["No", "Yes"],
        }
    )
    csv_path = tmp_path / "raw.csv"
    raw_df.to_csv(csv_path, index=False)
    return csv_path


def test_list_versions_returns_empty_when_db_missing(tmp_path: Path) -> None:
    """Devuelve lista vacía cuando el archivo DuckDB aún no existe."""
    db_path = tmp_path / "missing.duckdb"
    assert list_versions(db_path=db_path) == []


def test_write_and_read_features_roundtrip_and_metadata(tmp_path: Path) -> None:
    """Escribe y lee una versión verificando metadatos en DuckDB y datos devueltos."""
    db_path = tmp_path / "feature_store.duckdb"
    df = _sample_features_df()

    write_features(df, version="v1", db_path=db_path)

    with duckdb.connect(str(db_path), read_only=True) as con:
        stored = con.execute(f"SELECT * FROM {FEATURES_TABLE}").df()

    assert {"customer_id", "feature_version", "created_at"}.issubset(stored.columns)
    assert stored["customer_id"].tolist() == ["0001-A", "0002-B", "0003-C"]
    assert stored["feature_version"].unique().tolist() == ["v1"]
    assert stored["created_at"].isna().sum() == 0

    loaded = read_features("v1", db_path=db_path)
    assert loaded.index.name == ID_INDEX_NAME
    pd.testing.assert_frame_equal(loaded, df, check_dtype=False)


def test_multiple_versions_and_idempotent_overwrite(tmp_path: Path) -> None:
    """Gestiona múltiples versiones y sobrescribe una versión sin duplicar filas."""
    db_path = tmp_path / "feature_store.duckdb"
    df_v1 = _sample_features_df()
    df_v2 = df_v1.copy()
    df_v2["MonthlyCharges"] = df_v2["MonthlyCharges"] * 2.0

    write_features(df_v1, version="v1", db_path=db_path)
    write_features(df_v2, version="v2", db_path=db_path)
    assert list_versions(db_path=db_path) == ["v1", "v2"]

    # Sobrescribir v1 no debe duplicar filas
    df_v1_updated = df_v1.iloc[:2].copy()
    write_features(df_v1_updated, version="v1", db_path=db_path)

    loaded_v1 = read_features("v1", db_path=db_path)
    loaded_v2 = read_features("v2", db_path=db_path)

    assert len(loaded_v1) == 2
    assert len(loaded_v2) == 3
    assert loaded_v2.loc["0001-A", "MonthlyCharges"] == pytest.approx(59.70)


def test_read_features_raises_for_unknown_version(tmp_path: Path) -> None:
    """Lanza ValueError al solicitar una versión inexistente."""
    db_path = tmp_path / "feature_store.duckdb"
    write_features(_sample_features_df(), version="v1", db_path=db_path)

    with pytest.raises(ValueError, match="Versión no encontrada"):
        read_features("v99", db_path=db_path)


def test_build_features_main_writes_to_feature_store(tmp_path: Path) -> None:
    """Verifica que build_features.main persista en parquet y en el feature store."""
    raw_csv = _sample_raw_csv(tmp_path)
    output_parquet = tmp_path / "processed" / "features.parquet"
    db_path = tmp_path / "feature_store.duckdb"

    build_features_main(
        raw_path=raw_csv,
        output_path=output_parquet,
        feature_version="v1",
        db_path=db_path,
    )

    assert output_parquet.exists()
    assert list_versions(db_path=db_path) == ["v1"]

    from_store = read_features("v1", db_path=db_path)
    from_parquet = pd.read_parquet(output_parquet)

    assert from_store.isna().sum().sum() == 0
    pd.testing.assert_frame_equal(from_store, from_parquet, check_dtype=False)
