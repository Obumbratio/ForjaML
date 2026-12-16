"""Schemas Pydantic v2 para el servicio de inferencia de Telco Customer Churn."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# Mantener sincronizado con CATEGORICAL_CATEGORIES en src/features/build_features.py.
YesNo = Literal["No", "Yes"]
InternetAddon = Literal["No", "No internet service", "Yes"]

SAMPLE_REQUEST_EXAMPLE: dict[str, object] = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


class ChurnPredictionRequest(BaseModel):
    """Payload de entrada con las 19 columnas crudas requeridas por build_features."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [SAMPLE_REQUEST_EXAMPLE]},
    )

    # Valores categóricos alineados con CATEGORICAL_CATEGORIES en src/features/build_features.py
    gender: Literal["Female", "Male"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0)
    PhoneService: YesNo
    MultipleLines: Literal["No", "No phone service", "Yes"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: InternetAddon
    OnlineBackup: InternetAddon
    DeviceProtection: InternetAddon
    TechSupport: InternetAddon
    StreamingTV: InternetAddon
    StreamingMovies: InternetAddon
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Bank transfer (automatic)",
        "Credit card (automatic)",
        "Electronic check",
        "Mailed check",
    ]
    MonthlyCharges: float = Field(ge=0.0)
    TotalCharges: float = Field(ge=0.0)


class ChurnPredictionResponse(BaseModel):
    """Resultado de una predicción individual de churn."""

    prediction: Literal[0, 1]
    label: Literal["churn", "no_churn"]
    churn_probability: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.5, le=1.0)
    threshold: float = Field(ge=0.0, le=1.0)
    model_version: str


class HealthResponse(BaseModel):
    """Estado de disponibilidad del servicio y del modelo cargado."""

    status: Literal["ok", "unavailable"]
    model_loaded: bool


class ModelInfoResponse(BaseModel):
    """Metadatos del modelo actualmente servido en memoria."""

    model_name: str
    model_alias: str
    model_version: str
    run_id: str | None = None
    feature_count: int = Field(ge=1)
    threshold: float = Field(ge=0.0, le=1.0)
    loaded_at: datetime
