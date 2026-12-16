"""Registro persistente de predicciones en formato JSONL seguro para concurrencia."""

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any

logger = logging.getLogger(__name__)


def _build_log_record(
    *,
    request_id: str,
    model_version: str,
    input_data: dict[str, Any],
    output_data: dict[str, Any],
    latency_ms: float,
) -> dict[str, Any]:
    """Construye el diccionario serializable para una línea del log de predicciones."""
    return {
        "request_id": request_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_version": model_version,
        "input": input_data,
        "output": {
            "prediction": output_data["prediction"],
            "churn_probability": output_data["churn_probability"],
            "confidence": output_data["confidence"],
            "threshold": output_data["threshold"],
        },
        "latency_ms": round(latency_ms, 4),
    }


class PredictionLogger:
    """Escribe una línea JSON por predicción usando threading.Lock para seguridad en threadpool."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def log_prediction(
        self,
        *,
        request_id: str,
        model_version: str,
        input_data: dict[str, Any],
        output_data: dict[str, Any],
        latency_ms: float,
    ) -> None:
        """Registra una predicción en JSONL; ante errores de disco solo emite warning."""
        record = _build_log_record(
            request_id=request_id,
            model_version=model_version,
            input_data=input_data,
            output_data=output_data,
            latency_ms=latency_ms,
        )
        serialized = json.dumps(record, ensure_ascii=False)

        with self._lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(f"{serialized}\n")
            except OSError as exc:
                logger.warning(
                    "No se pudo escribir el registro de predicción en '%s': %s",
                    self.path,
                    exc,
                )
