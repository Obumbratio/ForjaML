"""Carga y limpieza inicial del dataset Telco Customer Churn."""

from pathlib import Path

import pandas as pd

DEFAULT_RAW_DATA_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "raw"
    / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

TARGET_COLUMN = "Churn"
TOTAL_CHARGES_COLUMN = "TotalCharges"
TARGET_MAPPING: dict[str, int] = {"No": 0, "Yes": 1}


def load_raw_data(path: Path | str = DEFAULT_RAW_DATA_PATH) -> pd.DataFrame:
    """Carga el archivo CSV crudo en un DataFrame."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {file_path}")
    return pd.read_csv(file_path)


def convert_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte la columna TotalCharges a tipo numérico coercing valores inválidos a NaN."""
    cleaned = df.copy()
    if TOTAL_CHARGES_COLUMN not in cleaned.columns:
        raise KeyError(f"Falta la columna requerida: {TOTAL_CHARGES_COLUMN}")
    cleaned[TOTAL_CHARGES_COLUMN] = pd.to_numeric(
        cleaned[TOTAL_CHARGES_COLUMN], errors="coerce"
    )
    return cleaned


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Elimina filas sin target e imputa nulos de TotalCharges con 0.0 (tenure = 0)."""
    cleaned = df.copy()
    if TARGET_COLUMN in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])
    if TOTAL_CHARGES_COLUMN in cleaned.columns:
        cleaned[TOTAL_CHARGES_COLUMN] = cleaned[TOTAL_CHARGES_COLUMN].fillna(0.0)
    return cleaned.reset_index(drop=True)


def encode_target(df: pd.DataFrame, target_col: str = TARGET_COLUMN) -> pd.DataFrame:
    """Convierte la columna objetivo Churn de Yes/No a valores binarios 1/0."""
    cleaned = df.copy()
    if target_col not in cleaned.columns:
        raise KeyError(f"Falta la columna objetivo: {target_col}")

    series = cleaned[target_col]
    if pd.api.types.is_numeric_dtype(series):
        invalid_numeric = ~series.isin([0, 1])
        if invalid_numeric.any():
            raise ValueError("La columna objetivo numérica solo debe contener 0 o 1.")
        cleaned[target_col] = series.astype(int)
        return cleaned

    normalized = series.astype(str).str.strip()
    mapped = normalized.map(TARGET_MAPPING)
    if mapped.isna().any():
        unknown = sorted(normalized[mapped.isna()].unique().tolist())
        raise ValueError(f"Valores inesperados en {target_col}: {unknown}")

    cleaned[target_col] = mapped.astype(int)
    return cleaned


def load_and_clean_data(path: Path | str = DEFAULT_RAW_DATA_PATH) -> pd.DataFrame:
    """Ejecuta la carga y limpieza básica del dataset Telco Customer Churn."""
    df = load_raw_data(path)
    df = convert_total_charges(df)
    df = handle_missing_values(df)
    df = encode_target(df)
    return df
