"""Compara metadatos y predicciones entre la API local y la API en Docker."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import httpx

DEFAULT_LOCAL_URL = "http://localhost:8001"
DEFAULT_DOCKER_URL = "http://localhost:8000"
DEFAULT_SAMPLE_PATH = Path(__file__).resolve().parents[1] / "examples" / "sample_request.json"
DEFAULT_TIMEOUT_SECONDS = 10.0
PROBABILITY_TOLERANCE = 1e-6


def _load_sample_payload(path: Path) -> dict[str, Any]:
    """Lee el payload base desde examples/sample_request.json."""
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de ejemplo: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _build_test_cases(base_payload: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Construye el caso base y las dos variantes requeridas para comparación."""
    return [
        ("sample_default", dict(base_payload)),
        ("two_year_tenure_60", {**base_payload, "Contract": "Two year", "tenure": 60}),
        ("tenure_0", {**base_payload, "tenure": 0}),
    ]


def _fetch_json(
    client: httpx.Client,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Ejecuta una petición HTTP esperando 200 y devuelve el cuerpo JSON."""
    response = client.request(method, path, json=payload)
    if response.status_code != 200:
        raise RuntimeError(f"HTTP {response.status_code} en {method} {path}: {response.text}")
    return dict(response.json())


def _format_prediction(body: dict[str, Any]) -> str:
    """Resume una respuesta de /predict para mostrarla en la tabla."""
    return f"pred={body['prediction']} ({body['label']}) p={body['churn_probability']:.4f}"


def _compare_model_info(
    local_client: httpx.Client,
    docker_client: httpx.Client,
) -> tuple[str, str, str, bool]:
    """Verifica que model_name y model_version coincidan entre ambos servicios."""
    local_info = _fetch_json(local_client, "GET", "/model-info")
    docker_info = _fetch_json(docker_client, "GET", "/model-info")

    local_summary = f"{local_info.get('model_name')} v{local_info.get('model_version')}"
    docker_summary = f"{docker_info.get('model_name')} v{docker_info.get('model_version')}"
    matched = local_info.get("model_name") == docker_info.get("model_name") and local_info.get(
        "model_version"
    ) == docker_info.get("model_version")
    return "model_info", local_summary, docker_summary, matched


def _compare_case(
    case_name: str,
    payload: dict[str, Any],
    local_client: httpx.Client,
    docker_client: httpx.Client,
) -> tuple[str, str, str, bool]:
    """Envía un payload a ambos endpoints /predict y compara salida con tolerancia 1e-6."""
    local_pred = _fetch_json(local_client, "POST", "/predict", payload=payload)
    docker_pred = _fetch_json(docker_client, "POST", "/predict", payload=payload)

    prob_diff = abs(
        float(local_pred["churn_probability"]) - float(docker_pred["churn_probability"])
    )
    matched = (
        local_pred["prediction"] == docker_pred["prediction"]
        and local_pred["label"] == docker_pred["label"]
        and prob_diff <= PROBABILITY_TOLERANCE
    )
    return (
        case_name,
        _format_prediction(local_pred),
        _format_prediction(docker_pred),
        matched,
    )


def _print_table(rows: list[tuple[str, str, str, bool]]) -> None:
    """Imprime la tabla alineada caso | local | docker | OK/FAIL."""
    headers = ("caso", "local", "docker", "estado")
    rendered = [(case, loc, doc, "OK" if ok else "FAIL") for case, loc, doc, ok in rows]
    widths = [max(len(headers[i]), *(len(row[i]) for row in rendered)) for i in range(len(headers))]
    fmt = " | ".join(f"{{:<{w}}}" for w in widths)
    print(fmt.format(*headers))
    print("-+-".join("-" * w for w in widths))
    for row in rendered:
        print(fmt.format(*row))


def compare_predictions(
    local_url: str = DEFAULT_LOCAL_URL,
    docker_url: str = DEFAULT_DOCKER_URL,
    sample_path: Path = DEFAULT_SAMPLE_PATH,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> int:
    """Compara /model-info y /predict entre local y Docker; devuelve 0 si coinciden o 1."""
    try:
        base_payload = _load_sample_payload(sample_path)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL al leer ejemplo ({sample_path}): {exc}")
        return 1

    rows: list[tuple[str, str, str, bool]] = []
    with (
        httpx.Client(base_url=local_url.rstrip("/"), timeout=timeout) as local_client,
        httpx.Client(base_url=docker_url.rstrip("/"), timeout=timeout) as docker_client,
    ):
        try:
            rows.append(_compare_model_info(local_client, docker_client))
        except Exception as exc:
            rows.append(("model_info", str(exc), "-", False))

        for case_name, payload in _build_test_cases(base_payload):
            try:
                rows.append(_compare_case(case_name, payload, local_client, docker_client))
            except Exception as exc:
                rows.append((case_name, str(exc), "-", False))

    _print_table(rows)
    return 0 if all(ok for _, _, _, ok in rows) else 1


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI para comparar API local vs Docker."""
    parser = argparse.ArgumentParser(
        description="Compara /model-info y /predict entre la API local y Docker."
    )
    parser.add_argument(
        "--local",
        default=DEFAULT_LOCAL_URL,
        help=f"URL base de la API local (por defecto: {DEFAULT_LOCAL_URL}).",
    )
    parser.add_argument(
        "--docker",
        default=DEFAULT_DOCKER_URL,
        help=f"URL base de la API en Docker (por defecto: {DEFAULT_DOCKER_URL}).",
    )
    parser.add_argument(
        "--sample",
        type=Path,
        default=DEFAULT_SAMPLE_PATH,
        help="Ruta al payload JSON base.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"Timeout por petición en segundos (por defecto: {DEFAULT_TIMEOUT_SECONDS}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    sys.exit(
        compare_predictions(
            local_url=args.local,
            docker_url=args.docker,
            sample_path=args.sample,
            timeout=args.timeout,
        )
    )
