"""Feature store local basado en DuckDB con versionado de features."""

from datetime import datetime, timezone
from pathlib import Path

import duckdb
import pandas as pd

DEFAULT_DB_PATH = Path(__file__).resolve().parents[2] / "data" / "feature_store.duckdb"
FEATURES_TABLE = "features"
ID_INDEX_NAME = "id"
METADATA_COLUMNS: tuple[str, ...] = ("customer_id", "feature_version", "created_at")


def _validate_version(version: str) -> str:
    """Valida y normaliza el identificador de versión."""
    normalized = version.strip()
    if not normalized:
        raise ValueError("La versión de features no puede estar vacía.")
    return normalized


def _table_exists(con: duckdb.DuckDBPyConnection, table_name: str = FEATURES_TABLE) -> bool:
    """Indica si la tabla de features existe en la base DuckDB."""
    row = con.execute(
        "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
        [table_name],
    ).fetchone()
    return bool(row and row[0] > 0)


def _prepare_payload(df: pd.DataFrame, version: str) -> pd.DataFrame:
    """Agrega customer_id, feature_version y created_at al DataFrame de features."""
    payload = df.copy()
    if "customer_id" in payload.columns:
        customer_ids = payload["customer_id"].astype(str)
        payload = payload.drop(columns=["customer_id"])
    else:
        customer_ids = pd.Series(payload.index.astype(str), index=payload.index)

    for meta_col in ("feature_version", "created_at"):
        if meta_col in payload.columns:
            payload = payload.drop(columns=[meta_col])

    feature_cols = list(payload.columns)
    payload["customer_id"] = customer_ids
    payload["feature_version"] = version
    payload["created_at"] = datetime.now(timezone.utc)

    return payload[[*METADATA_COLUMNS, *feature_cols]].reset_index(drop=True)


def _sync_table_schema(con: duckdb.DuckDBPyConnection) -> None:
    """Agrega en la tabla destino cualquier columna nueva presente en staged_features."""
    existing_cols = {
        row[0] for row in con.execute(f"DESCRIBE {FEATURES_TABLE}").fetchall()
    }
    staged_cols = con.execute("DESCRIBE staged_features").fetchall()
    for col_name, col_type, *_ in staged_cols:
        if col_name not in existing_cols:
            escaped = col_name.replace('"', '""')
            con.execute(f'ALTER TABLE {FEATURES_TABLE} ADD COLUMN "{escaped}" {col_type}')


def write_features(
    df: pd.DataFrame,
    version: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> None:
    """Guarda features versionadas en DuckDB con customer_id, feature_version y created_at."""
    normalized_version = _validate_version(version)
    if df.empty:
        raise ValueError("No se puede escribir un DataFrame vacío en el feature store.")

    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _prepare_payload(df, normalized_version)

    with duckdb.connect(str(path)) as con:
        con.register("staged_features", payload)
        con.execute("BEGIN TRANSACTION")
        try:
            if not _table_exists(con):
                con.execute(
                    f"CREATE TABLE {FEATURES_TABLE} AS SELECT * FROM staged_features"
                )
            else:
                _sync_table_schema(con)
                con.execute(
                    f"DELETE FROM {FEATURES_TABLE} WHERE feature_version = ?",
                    [normalized_version],
                )
                con.execute(
                    f"INSERT INTO {FEATURES_TABLE} BY NAME SELECT * FROM staged_features"
                )
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise


def read_features(
    version: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Lee las features de una versión específica y restaura customer_id como índice 'id'."""
    normalized_version = _validate_version(version)
    path = Path(db_path)
    if not path.exists():
        raise ValueError(f"Versión no encontrada en el feature store: {normalized_version}")

    with duckdb.connect(str(path), read_only=True) as con:
        if not _table_exists(con):
            raise ValueError(
                f"Versión no encontrada en el feature store: {normalized_version}"
            )
        result = con.execute(
            f"SELECT * FROM {FEATURES_TABLE} WHERE feature_version = ?",
            [normalized_version],
        ).df()

    if result.empty:
        raise ValueError(f"Versión no encontrada en el feature store: {normalized_version}")

    id_index = pd.Index(result["customer_id"].astype(str), name=ID_INDEX_NAME)
    features = result.drop(columns=list(METADATA_COLUMNS))
    features.index = id_index
    return features


def list_versions(db_path: Path | str = DEFAULT_DB_PATH) -> list[str]:
    """Devuelve las versiones de features disponibles ordenadas alfabéticamente."""
    path = Path(db_path)
    if not path.exists():
        return []

    with duckdb.connect(str(path), read_only=True) as con:
        if not _table_exists(con):
            return []
        rows = con.execute(
            f"SELECT DISTINCT feature_version FROM {FEATURES_TABLE} "
            "ORDER BY feature_version ASC"
        ).fetchall()

    return [str(row[0]) for row in rows]
