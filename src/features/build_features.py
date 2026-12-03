"""Ingeniería de características determinista para Telco Customer Churn."""

import argparse
from pathlib import Path
import re

import pandas as pd

from src.data.load_data import DEFAULT_RAW_DATA_PATH, TARGET_COLUMN, load_and_clean_data
from src.features.feature_store import DEFAULT_DB_PATH, write_features

ID_COLUMN = "customerID"
ID_INDEX_NAME = "id"

DEFAULT_FEATURES_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "features.parquet"
)

NUMERIC_COLUMNS: tuple[str, ...] = (
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
)

CATEGORICAL_CATEGORIES: dict[str, tuple[str, ...]] = {
    "gender": ("Female", "Male"),
    "Partner": ("No", "Yes"),
    "Dependents": ("No", "Yes"),
    "PhoneService": ("No", "Yes"),
    "MultipleLines": ("No", "No phone service", "Yes"),
    "InternetService": ("DSL", "Fiber optic", "No"),
    "OnlineSecurity": ("No", "No internet service", "Yes"),
    "OnlineBackup": ("No", "No internet service", "Yes"),
    "DeviceProtection": ("No", "No internet service", "Yes"),
    "TechSupport": ("No", "No internet service", "Yes"),
    "StreamingTV": ("No", "No internet service", "Yes"),
    "StreamingMovies": ("No", "No internet service", "Yes"),
    "Contract": ("Month-to-month", "One year", "Two year"),
    "PaperlessBilling": ("No", "Yes"),
    "PaymentMethod": (
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ),
}

YES_SERVICE_COLUMNS: tuple[str, ...] = (
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
)

ENGINEERED_COLUMNS: tuple[str, ...] = (
    "avg_charge_per_tenure",
    "num_services",
    "charge_per_service",
)


def _sanitize_column_name(name: str) -> str:
    """Normaliza nombres de columnas para evitar espacios y símbolos problemáticos."""
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", name)
    return re.sub(r"_+", "_", cleaned).strip("_")


def get_expected_feature_columns() -> list[str]:
    """Devuelve la lista determinista y ordenada de columnas de features."""
    categorical_cols = [
        _sanitize_column_name(f"{col}_{cat}")
        for col, categories in CATEGORICAL_CATEGORIES.items()
        for cat in categories
    ]
    return [*NUMERIC_COLUMNS, *ENGINEERED_COLUMNS, *categorical_cols]


def _extract_id_index(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    """Extrae customerID como índice 'id' y lo elimina de las columnas de features."""
    working = df.copy()
    if ID_COLUMN in working.columns:
        id_index = pd.Index(working[ID_COLUMN].astype(str), name=ID_INDEX_NAME)
        working = working.drop(columns=[ID_COLUMN])
    else:
        id_index = pd.Index(working.index.astype(str), name=ID_INDEX_NAME)
    return working, id_index


def _prepare_numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas numéricas requeridas a float sin valores nulos."""
    missing = [col for col in NUMERIC_COLUMNS if col not in df.columns]
    if missing:
        raise KeyError(f"Faltan columnas numéricas requeridas: {missing}")

    numeric_df = pd.DataFrame(index=df.index)
    for col in NUMERIC_COLUMNS:
        numeric_df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).astype(float)
    return numeric_df


def _create_business_features(df: pd.DataFrame, numeric_df: pd.DataFrame) -> pd.DataFrame:
    """Crea variables derivadas de negocio: gasto medio por mes, total de servicios y gasto por servicio."""
    tenure = numeric_df["tenure"]
    monthly = numeric_df["MonthlyCharges"]
    total = numeric_df["TotalCharges"]

    safe_tenure = tenure.where(tenure > 0, 1.0)
    avg_charge_per_tenure = (total / safe_tenure).where(tenure > 0, monthly)

    num_services = pd.Series(0, index=df.index, dtype=int)
    for col in YES_SERVICE_COLUMNS:
        if col in df.columns:
            num_services += (df[col].astype(str).str.strip() == "Yes").astype(int)
    if "InternetService" in df.columns:
        internet = df["InternetService"].astype(str).str.strip()
        num_services += (~internet.isin(["No", "nan", "None", ""])).astype(int)

    charge_per_service = monthly / (num_services + 1.0)

    return pd.DataFrame(
        {
            "avg_charge_per_tenure": avg_charge_per_tenure.astype(float),
            "num_services": num_services.astype(float),
            "charge_per_service": charge_per_service.astype(float),
        },
        index=df.index,
    )


def _encode_categorical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica one-hot encoding determinista sobre el catálogo fijo de categorías."""
    missing = [col for col in CATEGORICAL_CATEGORIES if col not in df.columns]
    if missing:
        raise KeyError(f"Faltan columnas categóricas requeridas: {missing}")

    encoded_parts: list[pd.DataFrame] = []
    for col, categories in CATEGORICAL_CATEGORIES.items():
        normalized = df[col].astype(str).str.strip()
        categorical = pd.Categorical(normalized, categories=list(categories))
        dummies = pd.get_dummies(categorical, prefix=col, dtype=int)
        dummies.index = df.index
        dummies.columns = [_sanitize_column_name(c) for c in dummies.columns]
        encoded_parts.append(dummies)

    return pd.concat(encoded_parts, axis=1)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transforma el dataset en una matriz determinista lista para scikit-learn."""
    working, id_index = _extract_id_index(df)
    has_target = TARGET_COLUMN in working.columns
    target = working[TARGET_COLUMN].astype(int) if has_target else None

    numeric_df = _prepare_numeric_features(working)
    business_df = _create_business_features(working, numeric_df)
    categorical_df = _encode_categorical_features(working)

    features = pd.concat([numeric_df, business_df, categorical_df], axis=1)
    features = features[get_expected_feature_columns()]

    if target is not None:
        features[TARGET_COLUMN] = target

    features.index = id_index
    return features


def main(
    raw_path: Path = DEFAULT_RAW_DATA_PATH,
    output_path: Path = DEFAULT_FEATURES_PATH,
    feature_version: str | None = "v1",
    db_path: Path | str | None = DEFAULT_DB_PATH,
) -> Path:
    """Carga datos crudos, construye features, guarda parquet y escribe al feature store."""
    raw_df = load_and_clean_data(raw_path)
    features_df = build_features(raw_df)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_parquet(output_path, index=True)

    if feature_version is not None and db_path is not None:
        write_features(features_df, version=feature_version, db_path=db_path)

    return output_path


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI para ejecutar la generación de features."""
    parser = argparse.ArgumentParser(
        description="Genera features de Telco Churn y las guarda en parquet y DuckDB."
    )
    parser.add_argument(
        "--version",
        default="v1",
        help="Versión de features para registrar en DuckDB (por defecto: v1).",
    )
    parser.add_argument(
        "--no-store",
        action="store_true",
        help="Omite la escritura en el feature store local.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    selected_version = None if args.no_store else args.version
    saved_path = main(feature_version=selected_version)
    print(f"Features guardadas en: {saved_path}")
    if selected_version is not None:
        print(f"Features registradas en store ({DEFAULT_DB_PATH}) versión: {selected_version}")
