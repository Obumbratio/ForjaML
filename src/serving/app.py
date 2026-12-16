"""Aplicación FastAPI para el servicio de predicción de churn de ForjaML."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import logging
from pathlib import Path
import time
from typing import Literal

from fastapi import FastAPI, HTTPException, Request, Response, status

from src.config import (
    get_app_version,
    get_prediction_log_path,
    get_prediction_threshold,
)
from src.features.build_features import get_expected_feature_columns
from src.serving.middleware import register_middlewares
from src.serving.model_loader import LoadedModel, load_model_from_registry
from src.serving.prediction_log import PredictionLogger
from src.serving.preprocess import request_to_features
from src.serving.schemas import (
    ChurnPredictionRequest,
    ChurnPredictionResponse,
    HealthResponse,
    ModelInfoResponse,
)

logger = logging.getLogger(__name__)

API_TITLE = "ForjaML Churn API"
PROBABILITY_DECIMALS = 4


def _get_loaded_model_or_503(request: Request) -> LoadedModel:
    """Obtiene el modelo cargado desde app.state o lanza HTTP 503."""
    loaded: LoadedModel | None = getattr(request.app.state, "model", None)
    if loaded is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Modelo no disponible en memoria.",
        )
    return loaded


def _build_prediction_response(
    churn_probability: float,
    threshold: float,
    model_version: str,
) -> ChurnPredictionResponse:
    """Construye la respuesta de predicción con probabilidades redondeadas a 4 decimales."""
    prediction: Literal[0, 1] = 1 if churn_probability >= threshold else 0
    label: Literal["churn", "no_churn"] = "churn" if prediction == 1 else "no_churn"
    confidence = max(churn_probability, 1.0 - churn_probability)

    return ChurnPredictionResponse(
        prediction=prediction,
        label=label,
        churn_probability=round(churn_probability, PROBABILITY_DECIMALS),
        confidence=round(confidence, PROBABILITY_DECIMALS),
        threshold=threshold,
        model_version=model_version,
    )


def create_app(
    model_loader: Callable[[], LoadedModel] = load_model_from_registry,
    prediction_log_path: Path | None = None,
) -> FastAPI:
    """Construye la aplicación FastAPI cargando el modelo únicamente durante el lifespan."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.model = None
        try:
            application.state.model = model_loader()
        except Exception:
            logger.exception("No se pudo cargar el modelo durante el arranque de la API.")
            application.state.model = None
        yield
        application.state.model = None

    application = FastAPI(
        title=API_TITLE,
        version=get_app_version(),
        lifespan=lifespan,
    )
    register_middlewares(application)
    resolved_log_path = (
        prediction_log_path
        if prediction_log_path is not None
        else get_prediction_log_path()
    )
    application.state.prediction_logger = PredictionLogger(resolved_log_path)

    @application.get("/health", response_model=HealthResponse)
    def health(request: Request, response: Response) -> HealthResponse:
        """Reporta el estado de salud del servicio y si el modelo está cargado."""
        loaded: LoadedModel | None = getattr(request.app.state, "model", None)
        if loaded is None:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
            return HealthResponse(status="unavailable", model_loaded=False)
        return HealthResponse(status="ok", model_loaded=True)

    @application.get("/model-info", response_model=ModelInfoResponse)
    def model_info(request: Request) -> ModelInfoResponse:
        """Devuelve metadatos del modelo cargado, conteo de features y umbral activo."""
        loaded = _get_loaded_model_or_503(request)
        return ModelInfoResponse(
            model_name=loaded.model_name,
            model_alias=loaded.model_alias,
            model_version=loaded.model_version,
            run_id=loaded.run_id,
            feature_count=len(get_expected_feature_columns()),
            threshold=get_prediction_threshold(),
            loaded_at=loaded.loaded_at,
        )

    @application.post("/predict", response_model=ChurnPredictionResponse)
    def predict(
        payload: ChurnPredictionRequest,
        request: Request,
    ) -> ChurnPredictionResponse:
        """Calcula la probabilidad y etiqueta de churn y registra la inferencia en JSONL."""
        loaded = _get_loaded_model_or_503(request)

        start = time.perf_counter()
        features = request_to_features(payload)
        churn_probability = float(loaded.model.predict_proba(features)[:, 1][0])
        latency_ms = (time.perf_counter() - start) * 1000.0

        threshold = get_prediction_threshold()
        response = _build_prediction_response(
            churn_probability=churn_probability,
            threshold=threshold,
            model_version=loaded.model_version,
        )

        request_id = request.state.request_id
        request.app.state.prediction_logger.log_prediction(
            request_id=request_id,
            model_version=loaded.model_version,
            input_data=payload.model_dump(),
            output_data={
                "prediction": response.prediction,
                "churn_probability": response.churn_probability,
                "confidence": response.confidence,
                "threshold": response.threshold,
            },
            latency_ms=latency_ms,
        )
        return response

    return application


app = create_app()
