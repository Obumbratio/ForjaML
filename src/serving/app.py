"""Aplicación FastAPI para el servicio de predicción de churn de ForjaML."""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, HTTPException, Request, Response, status

from src.config import get_app_version, get_prediction_threshold
from src.features.build_features import get_expected_feature_columns
from src.serving.model_loader import LoadedModel, load_model_from_registry
from src.serving.schemas import HealthResponse, ModelInfoResponse

logger = logging.getLogger(__name__)

API_TITLE = "ForjaML Churn API"


def create_app(
    model_loader: Callable[[], LoadedModel] = load_model_from_registry,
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
        loaded: LoadedModel | None = getattr(request.app.state, "model", None)
        if loaded is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Modelo no disponible en memoria.",
            )
        return ModelInfoResponse(
            model_name=loaded.model_name,
            model_alias=loaded.model_alias,
            model_version=loaded.model_version,
            run_id=loaded.run_id,
            feature_count=len(get_expected_feature_columns()),
            threshold=get_prediction_threshold(),
            loaded_at=loaded.loaded_at,
        )

    return application


app = create_app()
