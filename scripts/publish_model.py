"""Publica un modelo del MLflow Model Registry en GCS con la estructura de load_model_from_uri."""

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
import mlflow.artifacts
from google.cloud import storage
from mlflow.tracking import MlflowClient

from src.config import (
    MLFLOW_TRACKING_URI,
    REGISTERED_MODEL_NAME,
    STAGING_ALIAS,
    get_mlflow_tracking_uri,
)

DEFAULT_PREFIX = f"models/{REGISTERED_MODEL_NAME}/current"
MODEL_SUBDIR = "model"
MODEL_META_FILENAME = "model_meta.json"


@dataclass(frozen=True)
class PublishResult:
    """Resumen del resultado de una publicación hacia GCS."""

    model_name: str
    model_alias: str
    model_version: str
    run_id: str | None
    file_count: int
    total_bytes: int
    gcs_uri: str
    uploaded_blobs: tuple[str, ...]
    dry_run: bool


def _normalize_bucket_name(bucket: str) -> str:
    """Valida que el nombre del bucket no incluya 'gs://' ni barras."""
    cleaned = bucket.strip().rstrip("/")
    if not cleaned:
        raise ValueError("El argumento --bucket no puede estar vacío.")
    if cleaned.startswith("gs://"):
        raise ValueError("El argumento --bucket debe indicarse sin el prefijo 'gs://'.")
    return cleaned


def _normalize_prefix(prefix: str) -> str:
    """Normaliza el prefijo GCS sin barras al inicio ni al final."""
    cleaned = prefix.strip().strip("/")
    if not cleaned:
        raise ValueError("El argumento --prefix no puede estar vacío.")
    return cleaned


def resolve_model_version(
    tracking_uri: str,
    model_name: str,
    alias: str,
) -> tuple[str, str | None]:
    """Resuelve un alias en MLflow Model Registry devolviendo (version, run_id)."""
    client = MlflowClient(tracking_uri=tracking_uri)
    model_version = client.get_model_version_by_alias(name=model_name, alias=alias)
    return str(model_version.version), model_version.run_id


def download_model_artifacts(
    tracking_uri: str,
    model_name: str,
    version: str,
    dst_dir: Path,
) -> Path:
    """Descarga los artefactos del modelo registrado en un directorio temporal local."""
    mlflow.set_tracking_uri(tracking_uri)
    model_uri = f"models:/{model_name}/{version}"
    downloaded = mlflow.artifacts.download_artifacts(
        artifact_uri=model_uri,
        dst_path=str(dst_dir),
    )
    return Path(downloaded)


def build_model_metadata(
    *,
    model_name: str,
    alias: str,
    version: str,
    run_id: str | None,
    tracking_uri: str,
) -> dict[str, Any]:
    """Construye el diccionario de metadatos para model_meta.json."""
    return {
        "model_name": model_name,
        "model_alias": alias,
        "model_version": version,
        "run_id": run_id,
        "published_at": datetime.now(UTC).isoformat(),
        "source_tracking_uri": tracking_uri,
    }


def collect_artifact_files(model_dir: Path) -> list[tuple[Path, str]]:
    """Lista los archivos de artefactos ordenados con rutas relativas en formato POSIX ('/')."""
    files = sorted(path for path in model_dir.rglob("*") if path.is_file())
    return [(path, path.relative_to(model_dir).as_posix()) for path in files]


def _delete_existing_prefix(bucket: Any, prefix: str) -> int:
    """Borra los blobs existentes bajo <prefix>/ para evitar archivos residuales."""
    deleted = 0
    for existing_blob in list(bucket.list_blobs(prefix=f"{prefix}/")):
        existing_blob.delete()
        deleted += 1
    return deleted


def upload_model_bundle(
    *,
    storage_client: Any,
    bucket_name: str,
    prefix: str,
    model_dir: Path,
    meta_file: Path,
    dry_run: bool = False,
) -> tuple[tuple[str, ...], int]:
    """Sube los artefactos bajo <prefix>/model/ y <prefix>/model_meta.json (o simula dry-run)."""
    artifact_files = collect_artifact_files(model_dir)
    planned_uploads: list[tuple[Path, str, str | None]] = [
        (local_path, f"{prefix}/{MODEL_SUBDIR}/{rel_posix}", None)
        for local_path, rel_posix in artifact_files
    ]
    planned_uploads.append((meta_file, f"{prefix}/{MODEL_META_FILENAME}", "application/json"))

    total_bytes = sum(local_path.stat().st_size for local_path, _, _ in planned_uploads)
    blob_names = tuple(blob_name for _, blob_name, _ in planned_uploads)

    if dry_run:
        print(f"[DRY-RUN] Se borraría contenido previo bajo gs://{bucket_name}/{prefix}/")
        for local_path, blob_name, _ in planned_uploads:
            size = local_path.stat().st_size
            print(f"[DRY-RUN] Subiría gs://{bucket_name}/{blob_name} ({size} bytes)")
        return blob_names, total_bytes

    bucket = storage_client.bucket(bucket_name)
    _delete_existing_prefix(bucket, prefix)

    for local_path, blob_name, content_type in planned_uploads:
        blob = bucket.blob(blob_name)
        if content_type is not None:
            blob.upload_from_filename(str(local_path), content_type=content_type)
        else:
            blob.upload_from_filename(str(local_path))

    return blob_names, total_bytes


def publish_model(
    *,
    bucket: str,
    model_name: str = REGISTERED_MODEL_NAME,
    alias: str = STAGING_ALIAS,
    tracking_uri: str | None = None,
    prefix: str = DEFAULT_PREFIX,
    dry_run: bool = False,
    storage_client: Any | None = None,
) -> PublishResult:
    """Resuelve el alias en MLflow, descarga artefactos y los publica en GCS."""
    bucket_name = _normalize_bucket_name(bucket)
    normalized_prefix = _normalize_prefix(prefix)
    resolved_uri = tracking_uri or get_mlflow_tracking_uri()

    version, run_id = resolve_model_version(
        tracking_uri=resolved_uri,
        model_name=model_name,
        alias=alias,
    )
    metadata = build_model_metadata(
        model_name=model_name,
        alias=alias,
        version=version,
        run_id=run_id,
        tracking_uri=resolved_uri,
    )

    client = storage_client
    if not dry_run and client is None:
        client = storage.Client()

    with tempfile.TemporaryDirectory(prefix="forjaml-publish-") as tmp_root:
        root_path = Path(tmp_root)
        artifacts_dir = root_path / "downloaded"
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        model_dir = download_model_artifacts(
            tracking_uri=resolved_uri,
            model_name=model_name,
            version=version,
            dst_dir=artifacts_dir,
        )

        meta_file = root_path / MODEL_META_FILENAME
        meta_file.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

        uploaded_blobs, total_bytes = upload_model_bundle(
            storage_client=client,
            bucket_name=bucket_name,
            prefix=normalized_prefix,
            model_dir=model_dir,
            meta_file=meta_file,
            dry_run=dry_run,
        )

    return PublishResult(
        model_name=model_name,
        model_alias=alias,
        model_version=version,
        run_id=run_id,
        file_count=len(uploaded_blobs),
        total_bytes=total_bytes,
        gcs_uri=f"gs://{bucket_name}/{normalized_prefix}",
        uploaded_blobs=uploaded_blobs,
        dry_run=dry_run,
    )


def _format_size(total_bytes: int) -> str:
    """Formatea un tamaño en bytes de forma legible (B, KB o MB)."""
    if total_bytes >= 1024 * 1024:
        return f"{total_bytes / (1024 * 1024):.2f} MB ({total_bytes} bytes)"
    if total_bytes >= 1024:
        return f"{total_bytes / 1024:.2f} KB ({total_bytes} bytes)"
    return f"{total_bytes} bytes"


def _print_summary(result: PublishResult) -> None:
    """Imprime un resumen claro de la publicación o simulación."""
    mode = "SIMULACIÓN (dry-run)" if result.dry_run else "PUBLICACIÓN COMPLETADA"
    print(f"\n=== {mode} ===")
    print(f"Modelo:          {result.model_name}@{result.model_alias} (v{result.model_version})")
    print(f"Run ID:          {result.run_id}")
    print(f"Archivos:        {result.file_count}")
    print(f"Tamaño total:    {_format_size(result.total_bytes)}")
    print(f"FORJAML_MODEL_URI={result.gcs_uri}")


def _parse_args() -> argparse.Namespace:
    """Parsea los argumentos CLI de publish_model.py."""
    parser = argparse.ArgumentParser(
        description="Publica en GCS un modelo del MLflow Model Registry para Cloud Run."
    )
    parser.add_argument(
        "--bucket",
        required=True,
        help="Nombre del bucket GCS sin 'gs://' (obligatorio).",
    )
    parser.add_argument(
        "--model-name",
        default=REGISTERED_MODEL_NAME,
        help=f"Nombre del modelo registrado (por defecto: {REGISTERED_MODEL_NAME}).",
    )
    parser.add_argument(
        "--alias",
        default=STAGING_ALIAS,
        help=f"Alias del modelo en el registry (por defecto: {STAGING_ALIAS}).",
    )
    parser.add_argument(
        "--tracking-uri",
        default=get_mlflow_tracking_uri(),
        help=f"URI de MLflow (default: MLFLOW_TRACKING_URI o {MLFLOW_TRACKING_URI}).",
    )
    parser.add_argument(
        "--prefix",
        default=DEFAULT_PREFIX,
        help=f"Prefijo destino dentro del bucket (por defecto: {DEFAULT_PREFIX}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Descarga los artefactos y muestra qué subiría, sin escribir en GCS.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    try:
        publish_result = publish_model(
            bucket=args.bucket,
            model_name=args.model_name,
            alias=args.alias,
            tracking_uri=args.tracking_uri,
            prefix=args.prefix,
            dry_run=args.dry_run,
        )
    except Exception as exc:
        print(f"ERROR al publicar el modelo: {exc}", file=sys.stderr)
        sys.exit(1)
    _print_summary(publish_result)
