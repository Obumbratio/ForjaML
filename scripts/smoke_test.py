"""Smoke test end-to-end contra la API de serving levantada con el modelo real."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "sample_request.json"
DEFAULT_TIMEOUT_SECONDS = 10.0


def _load_sample_payload(path: Path) -> dict[str, Any]:
    """Lee el payload JSON de ejemplo desde disco."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de ejemplo: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_health(client: httpx.Client) -> tuple[bool, str]:
    """Verifica GET /health con status 200 y modelo cargado."""
    response = client.get("/health")
    if response.status_code != 200:
        return False, f"HTTP {response.status_code}: {response.text}"
    body = response.json()
    ok = body.get("status") == "ok" and body.get("model_loaded") is True
    return ok, f"status={body.get('status')}, model_loaded={body.get('model_loaded')}"


def _check_model_info(client: httpx.Client) -> tuple[bool, str]:
    """Verifica GET /model-info con status 200 y metadatos del modelo."""
    response = client.get("/model-info")
    if response.status_code != 200:
        return False, f"HTTP {response.status_code}: {response.text}"
    body = response.json()
    ok = (
        bool(body.get("model_name"))
        and bool(body.get("model_version"))
        and int(body.get("feature_count", 0)) > 0
    )
    return (
        ok,
        f"{body.get('model_name')}@{body.get('model_alias')} v{body.get('model_version')} "
        f"(features={body.get('feature_count')}, threshold={body.get('threshold')})",
    )


def _check_predict(client: httpx.Client, payload: dict[str, Any]) -> tuple[bool, str]:
    """Verifica POST /predict con status 200 y estructura de respuesta válida."""
    response = client.post("/predict", json=payload)
    if response.status_code != 200:
        return False, f"HTTP {response.status_code}: {response.text}"
    body = response.json()
    prob = body.get("churn_probability")
    conf = body.get("confidence")
    ok = (
        body.get("prediction") in (0, 1)
        and body.get("label") in ("churn", "no_churn")
        and isinstance(prob, (int, float))
        and 0.0 <= prob <= 1.0
        and isinstance(conf, (int, float))
        and 0.5 <= conf <= 1.0
    )
    return (
        ok,
        f"prediction={body.get('prediction')}, label={body.get('label')}, "
        f"prob={prob}, conf={conf}, version={body.get('model_version')}",
    )


def run_smoke_test(
    base_url: str = DEFAULT_BASE_URL,
    sample_path: Path = DEFAULT_SAMPLE_PATH,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    """Ejecuta los checks contra /health, /model-info y /predict; devuelve 0 si pasan o 1."""
    normalized_url = base_url.rstrip("/")
    try:
        payload = _load_sample_payload(sample_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL  sample payload ({sample_path}): {exc}")
        return 1

    checks = [
        ("GET  /health", lambda c: _check_health(c)),
        ("GET  /model-info", lambda c: _check_model_info(c)),
        ("POST /predict", lambda c: _check_predict(c, payload)),
    ]

    all_passed = True
    print(f"Ejecutando smoke test contra {normalized_url}")
    with httpx.Client(base_url=normalized_url, timeout=timeout) as client:
        for label, check_fn in checks:
            try:
                passed, detail = check_fn(client)
            except Exception as exc:
                passed, detail = False, f"{type(exc).__name__}: {exc}"

            status_text = "OK  " if passed else "FAIL"
            print(f"[{status_text}] {label} -> {detail}")
            if not passed:
                all_passed = False

    return 0 if all_passed else 1


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI del smoke test."""
    parser = argparse.ArgumentParser(
        description="Ejecuta un smoke test contra la API de serving de ForjaML."
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_BASE_URL,
        help=f"URL base de la API (por defecto: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
        help="Ruta al JSON de ejemplo para POST /predict.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Timeout por request en segundos (por defecto: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(
        run_smoke_test(
            base_url=args.url,
            sample_path=args.sample,
            timeout=args.timeout,
        )
    )
