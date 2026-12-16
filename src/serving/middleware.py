"""Middlewares de CORS, request logging, configuración de logging y manejo uniforme de errores."""

import logging
import time
from collections.abc import Awaitable, Callable
from uuid import uuid4

from fastapi import FastAPI, Request, Response, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.config import get_cors_origins, get_log_level

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
PROCESS_TIME_HEADER = "X-Process-Time-Ms"

_LOGGING_CONFIGURED = False

_HTTP_ERROR_CODES: dict[int, str] = {
    status.HTTP_400_BAD_REQUEST: "bad_request",
    status.HTTP_401_UNAUTHORIZED: "unauthorized",
    status.HTTP_403_FORBIDDEN: "forbidden",
    status.HTTP_404_NOT_FOUND: "not_found",
    status.HTTP_405_METHOD_NOT_ALLOWED: "method_not_allowed",
    status.HTTP_422_UNPROCESSABLE_CONTENT: "validation_error",
    status.HTTP_500_INTERNAL_SERVER_ERROR: "internal_error",
    status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
}


def configure_logging() -> None:
    """Configura el logging de la aplicación una sola vez con timestamp y nivel."""
    global _LOGGING_CONFIGURED
    if _LOGGING_CONFIGURED:
        return

    level_name = get_log_level()
    level = getattr(logging, level_name, logging.INFO)
    root_logger = logging.getLogger()

    if not root_logger.handlers:
        logging.basicConfig(
            level=level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S%z",
        )
    else:
        root_logger.setLevel(level)

    _LOGGING_CONFIGURED = True


def _resolve_request_id(request: Request) -> str:
    """Obtiene el request_id desde request.state, header o genera un uuid4."""
    state_id = getattr(request.state, "request_id", None)
    if isinstance(state_id, str) and state_id.strip():
        return state_id
    header_id = request.headers.get(REQUEST_ID_HEADER, "").strip()
    return header_id or str(uuid4())


def _http_error_code(status_code: int) -> str:
    """Traduce un código HTTP a un identificador uniforme de error."""
    return _HTTP_ERROR_CODES.get(status_code, f"http_{status_code}")


def _validation_exception_handler(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Devuelve HTTP 422 con formato uniforme incluyendo request_id."""
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        content={
            "error": "validation_error",
            "detail": jsonable_encoder(exc.errors()),
            "request_id": _resolve_request_id(request),
        },
    )


def _http_exception_handler(
    request: Request,
    exc: StarletteHTTPException,
) -> JSONResponse:
    """Devuelve errores HTTPException con formato uniforme incluyendo request_id."""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": _http_error_code(exc.status_code),
            "detail": exc.detail,
            "request_id": _resolve_request_id(request),
        },
        headers=exc.headers,
    )


def _unhandled_exception_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Loggea el traceback completo y devuelve HTTP 500 sin detalles internos al cliente."""
    request_id = _resolve_request_id(request)
    logger.exception(
        "Error interno no manejado en %s %s [request_id=%s]",
        request.method,
        request.url.path,
        request_id,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_error",
            "request_id": request_id,
        },
    )


def register_exception_handlers(application: FastAPI) -> None:
    """Registra los manejadores de excepciones con respuesta JSON uniforme."""
    application.add_exception_handler(
        RequestValidationError,
        _validation_exception_handler,  # type: ignore[arg-type]
    )
    application.add_exception_handler(
        StarletteHTTPException,
        _http_exception_handler,  # type: ignore[arg-type]
    )
    application.add_exception_handler(Exception, _unhandled_exception_handler)


def register_middlewares(application: FastAPI) -> None:
    """Registra logging, CORS, middleware de request logging y exception handlers."""
    configure_logging()
    register_exception_handlers(application)

    origins = get_cors_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def request_logging_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        request_id = request.headers.get(REQUEST_ID_HEADER, "").strip() or str(uuid4())
        request.state.request_id = request_id
        start = time.perf_counter()

        try:
            response = await call_next(request)
        except Exception as exc:
            response = _unhandled_exception_handler(request, exc)

        duration_ms = (time.perf_counter() - start) * 1000.0
        response.headers[REQUEST_ID_HEADER] = request_id
        response.headers[PROCESS_TIME_HEADER] = f"{duration_ms:.2f}"
        logger.info(
            "%s %s status=%s duration_ms=%.2f request_id=%s",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response
