"""Entrenamiento de modelos de churn con tracking local en MLflow."""

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any

import mlflow
from mlflow.models import infer_signature
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data.load_data import TARGET_COLUMN
from src.features.feature_store import DEFAULT_DB_PATH, read_features

EXPERIMENT_NAME = "forjaml-churn"
DEFAULT_MLRUNS_DIR = Path("./mlruns")
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
SUPPORTED_MODELS: tuple[str, ...] = (
    "logistic_regression",
    "random_forest",
    "xgboost",
)


@dataclass(frozen=True)
class TrainResult:
    """Resumen del resultado de una corrida de entrenamiento."""

    run_id: str
    model_name: str
    feature_version: str
    metrics: dict[str, float]


def compute_scale_pos_weight(y_train: pd.Series) -> float:
    """Calcula la razón negativos/positivos en y_train para desbalance en XGBoost."""
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    if n_pos == 0:
        raise ValueError("y_train no contiene ejemplos positivos (Churn=1).")
    return float(n_neg / n_pos)


def build_model(
    model_name: str,
    random_state: int = DEFAULT_RANDOM_STATE,
    scale_pos_weight: float = 1.0,
) -> BaseEstimator:
    """Instancia un modelo soportado con semilla fija y manejo de desbalance."""
    normalized = model_name.strip().lower()
    if normalized == "logistic_regression":
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        )
    if normalized == "random_forest":
        return RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
    if normalized == "xgboost":
        return XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    raise ValueError(
        f"Modelo no soportado: '{model_name}'. Opciones válidas: {list(SUPPORTED_MODELS)}"
    )


def resolve_model(
    model: str | BaseEstimator,
    random_state: int = DEFAULT_RANDOM_STATE,
    scale_pos_weight: float = 1.0,
) -> tuple[str, BaseEstimator]:
    """Resuelve un nombre o estimador ya instanciado a (nombre, estimador)."""
    if isinstance(model, str):
        normalized = model.strip().lower()
        return normalized, build_model(
            normalized,
            random_state=random_state,
            scale_pos_weight=scale_pos_weight,
        )
    return type(model).__name__, model


def split_features_and_target(
    df: pd.DataFrame,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separa matriz de features X y vector objetivo y."""
    if target_col not in df.columns:
        raise KeyError(f"Falta la columna objetivo '{target_col}' en las features.")
    features = df.drop(columns=[target_col])
    target = df[target_col].astype(int)
    return features, target


def split_train_test(
    features: pd.DataFrame,
    target: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Realiza un split estratificado train/test con semilla fija."""
    return train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )


def _predict_positive_scores(model: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Obtiene probabilidades o puntajes continuos de la clase positiva para ROC-AUC."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if hasattr(model, "decision_function"):
        return np.asarray(model.decision_function(X), dtype=float)
    raise TypeError("El modelo debe implementar predict_proba o decision_function.")


def evaluate_model(
    model: BaseEstimator,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Calcula ROC-AUC, F1, precision y recall sobre el conjunto de prueba."""
    y_pred = model.predict(X_test)
    y_scores = _predict_positive_scores(model, X_test)
    return {
        "roc_auc": float(roc_auc_score(y_test, y_scores)),
        "f1": float(f1_score(y_test, y_pred, zero_division=0)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, zero_division=0)),
    }


def _extract_loggable_params(
    model: BaseEstimator,
    model_name: str,
    test_size: float,
    random_state: int,
    n_train: int,
    n_test: int,
) -> dict[str, Any]:
    """Extrae hiperparámetros escalares del modelo y del split para MLflow."""
    params: dict[str, Any] = {
        "model_name": model_name,
        "test_size": test_size,
        "random_state": random_state,
        "n_train": n_train,
        "n_test": n_test,
    }
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    for key, value in estimator.get_params(deep=False).items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            params[key] = value
    return params


def _configure_mlflow(
    tracking_dir: Path | str,
    experiment_name: str,
) -> str:
    """Configura el tracking local de MLflow en mlruns/ y activa el experimento."""
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    tracking_path = Path(tracking_dir).resolve()
    tracking_path.mkdir(parents=True, exist_ok=True)
    tracking_uri = tracking_path.as_uri()
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def _fit_and_log_run(
    model: str | BaseEstimator,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    feature_version: str,
    test_size: float,
    random_state: int,
    scale_pos_weight: float,
) -> TrainResult:
    """Entrena un estimador sobre un split dado y registra el run completo en MLflow."""
    model_name, estimator = resolve_model(
        model,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
    )
    estimator.fit(X_train, y_train)
    metrics = evaluate_model(estimator, X_test, y_test)
    params = _extract_loggable_params(
        model=estimator,
        model_name=model_name,
        test_size=test_size,
        random_state=random_state,
        n_train=len(X_train),
        n_test=len(X_test),
    )

    with mlflow.start_run(run_name=f"{model_name}-{feature_version}") as run:
        mlflow.set_tag("feature_version", feature_version)
        mlflow.set_tag("model_name", model_name)
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)

        signature = infer_signature(X_train, estimator.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=estimator,
            name="model",
            signature=signature,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        run_id = run.info.run_id

    return TrainResult(
        run_id=run_id,
        model_name=model_name,
        feature_version=feature_version,
        metrics=metrics,
    )


def train_model(
    model: str | BaseEstimator = "logistic_regression",
    feature_version: str = "v1",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    db_path: Path | str = DEFAULT_DB_PATH,
    tracking_dir: Path | str = DEFAULT_MLRUNS_DIR,
    experiment_name: str = EXPERIMENT_NAME,
) -> TrainResult:
    """Entrena un modelo desde el feature store y registra la corrida en MLflow."""
    df = read_features(version=feature_version, db_path=db_path)
    X, y = split_features_and_target(df)
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )
    scale_pos_weight = compute_scale_pos_weight(y_train)
    _configure_mlflow(tracking_dir=tracking_dir, experiment_name=experiment_name)

    return _fit_and_log_run(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_version=feature_version,
        test_size=test_size,
        random_state=random_state,
        scale_pos_weight=scale_pos_weight,
    )


def train_all_models(
    feature_version: str = "v1",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    db_path: Path | str = DEFAULT_DB_PATH,
    tracking_dir: Path | str = DEFAULT_MLRUNS_DIR,
    experiment_name: str = EXPERIMENT_NAME,
) -> list[TrainResult]:
    """Entrena los tres modelos con exactamente el mismo split y semilla para compararlos."""
    df = read_features(version=feature_version, db_path=db_path)
    X, y = split_features_and_target(df)
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )
    scale_pos_weight = compute_scale_pos_weight(y_train)
    _configure_mlflow(tracking_dir=tracking_dir, experiment_name=experiment_name)

    return [
        _fit_and_log_run(
            model=model_name,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            feature_version=feature_version,
            test_size=test_size,
            random_state=random_state,
            scale_pos_weight=scale_pos_weight,
        )
        for model_name in SUPPORTED_MODELS
    ]


def _print_results_summary(results: list[TrainResult]) -> None:
    """Imprime un resumen tabular ordenado por ROC-AUC descendente."""
    ordered = sorted(results, key=lambda r: r.metrics["roc_auc"], reverse=True)
    header = (
        f"{'Modelo':<22} {'ROC-AUC':>8} {'F1':>8} {'Precision':>10} {'Recall':>8}  Run ID"
    )
    print(header)
    print("-" * len(header))
    for res in ordered:
        m = res.metrics
        print(
            f"{res.model_name:<22} {m['roc_auc']:>8.4f} {m['f1']:>8.4f} "
            f"{m['precision']:>10.4f} {m['recall']:>8.4f}  {res.run_id}"
        )


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI para ejecutar uno o todos los modelos."""
    parser = argparse.ArgumentParser(
        description="Entrena modelos de churn usando features versionadas y MLflow."
    )
    parser.add_argument(
        "--model",
        default="logistic_regression",
        choices=list(SUPPORTED_MODELS),
        help="Modelo individual a entrenar (ignorado si se usa --all).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="train_all",
        help="Entrena los tres modelos con el mismo split y semilla.",
    )
    parser.add_argument(
        "--feature-version",
        default="v1",
        help="Versión de features a leer desde DuckDB (por defecto: v1).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Proporción del conjunto de prueba (por defecto: 0.2).",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Semilla fija para reproducibilidad (por defecto: 42).",
    )
    parser.add_argument(
        "--tracking-dir",
        default=str(DEFAULT_MLRUNS_DIR),
        help="Carpeta local de MLflow (por defecto: ./mlruns).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    tracking_dir = Path(args.tracking_dir)
    if args.train_all:
        all_results = train_all_models(
            feature_version=args.feature_version,
            test_size=args.test_size,
            random_state=args.random_state,
            tracking_dir=tracking_dir,
        )
        _print_results_summary(all_results)
    else:
        single_result = train_model(
            model=args.model,
            feature_version=args.feature_version,
            test_size=args.test_size,
            random_state=args.random_state,
            tracking_dir=tracking_dir,
        )
        _print_results_summary([single_result])
    print(f"\nRuns guardados en: {tracking_dir.resolve()} (experimento: '{EXPERIMENT_NAME}')")
