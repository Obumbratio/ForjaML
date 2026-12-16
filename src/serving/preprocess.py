"""Puente de preprocesamiento entre el request de la API y el modelo."""

import pandas as pd

from src.features.build_features import (
    ID_COLUMN,
    build_features,
    get_expected_feature_columns,
)
from src.serving.schemas import ChurnPredictionRequest

SYNTHETIC_CUSTOMER_ID = "api-request"


def request_to_features(req: ChurnPredictionRequest) -> pd.DataFrame:
    """Convierte un ChurnPredictionRequest en un DataFrame de 1 fila listo para inferencia."""
    payload = {ID_COLUMN: SYNTHETIC_CUSTOMER_ID, **req.model_dump()}
    raw_df = pd.DataFrame([payload])
    features = build_features(raw_df)
    return features[get_expected_feature_columns()]
