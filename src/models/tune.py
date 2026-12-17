"""Optimización de hiperparámetros con Optuna y runs anidados en MLflow (SQLite)."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from src.config import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_TRACKING_URI,
    configure_mlflow,
    get_mlflow_tracking_uri,
)
from src.features.feature_store import DEFAULT_DB_PATH, read_features
from src.models.train import (
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    compute_scale_pos_weight,
    evaluate_model,
    split_features_and_target,
    split_train_test,
)

DEFAULT_N_TRIALS = 30
DEFAULT_CV_FOLDS = 5
BEST_BASELINE_MODEL = "xgboost"


@dataclass(frozen=True)
class TuneResult:
    """Resumen de la optimización de hiperparámetros con Optuna."""

    parent_run_id: str
    final_run_id: str
    feature_version: str
    n_trials: int
    best_cv_roc_auc: float
    best_params: dict[str, Any]
    test_metrics: dict[str, float]


def suggest_xgboost_params(trial: optuna.Trial) -> dict[str, Any]:
    """Define el espacio de búsqueda de hiperparámetros para XGBoost."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 500),
        "max_depth": trial.suggest_int("max_depth", 2, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
    }


def _build_xgb_estimator(
    params: dict[str, Any],
    scale_pos_weight: float,
    random_state: int,
) -> XGBClassifier:
    """Instancia XGBClassifier con hiperparámetros candidatos y manejo de desbalance."""
    return XGBClassifier(
        **params,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
    )


def cross_validate_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict[str, Any],
    cv_folds: int = DEFAULT_CV_FOLDS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> float:
    """Evalúa hiperparámetros con validación cruzada estratificada usando ROC-AUC."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scores: list[float] = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

        fold_spw = compute_scale_pos_weight(y_tr)
        model = _build_xgb_estimator(
            params=params,
            scale_pos_weight=fold_spw,
            random_state=random_state,
        )
        model.fit(X_tr, y_tr)
        y_proba = model.predict_proba(X_val)[:, 1]
        scores.append(float(roc_auc_score(y_val, y_proba)))

    return float(np.mean(scores))


def _run_optuna_study(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_version: str,
    n_trials: int,
    cv_folds: int,
    test_size: float,
    random_state: int,
) -> tuple[str, dict[str, Any], float]:
    """Ejecuta Optuna bajo un run padre con un run anidado por trial."""
    with mlflow.start_run(run_name=f"{BEST_BASELINE_MODEL}-optuna-{feature_version}") as parent_run:
        mlflow.set_tag("feature_version", feature_version)
        mlflow.set_tag("model_name", BEST_BASELINE_MODEL)
        mlflow.set_tag("tuning", "optuna")
        mlflow.set_tag("run_role", "optuna_study")
        mlflow.log_params(
            {
                "model_name": BEST_BASELINE_MODEL,
                "n_trials": n_trials,
                "cv_folds": cv_folds,
                "test_size": test_size,
                "random_state": random_state,
            }
        )

        def objective(trial: optuna.Trial) -> float:
            params = suggest_xgboost_params(trial)
            cv_roc_auc = cross_validate_xgboost(
                X_train=X_train,
                y_train=y_train,
                params=params,
                cv_folds=cv_folds,
                random_state=random_state,
            )
            with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
                mlflow.set_tag("feature_version", feature_version)
                mlflow.set_tag("model_name", BEST_BASELINE_MODEL)
                mlflow.set_tag("trial_number", str(trial.number))
                mlflow.log_params(params)
                mlflow.log_metric("cv_roc_auc", cv_roc_auc)
            return cv_roc_auc

        sampler = optuna.samplers.TPESampler(seed=random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=n_trials)

        best_params = dict(study.best_params)
        best_cv_roc_auc = float(study.best_value)
        mlflow.log_metric("best_cv_roc_auc", best_cv_roc_auc)
        parent_run_id = parent_run.info.run_id

    return parent_run_id, best_params, best_cv_roc_auc


def _train_and_log_best_model(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    best_params: dict[str, Any],
    best_cv_roc_auc: float,
    parent_run_id: str,
    feature_version: str,
    n_trials: int,
    cv_folds: int,
    test_size: float,
    random_state: int,
) -> tuple[str, dict[str, float]]:
    """Entrena el modelo final con los mejores parámetros y lo registra en un run dedicado."""
    scale_pos_weight = compute_scale_pos_weight(y_train)
    best_model = _build_xgb_estimator(
        params=best_params,
        scale_pos_weight=scale_pos_weight,
        random_state=random_state,
    )
    best_model.fit(X_train, y_train)
    test_metrics = evaluate_model(best_model, X_test, y_test)

    with mlflow.start_run(run_name=f"{BEST_BASELINE_MODEL}-tuned-{feature_version}") as final_run:
        mlflow.set_tag("feature_version", feature_version)
        mlflow.set_tag("model_name", BEST_BASELINE_MODEL)
        mlflow.set_tag("tuning", "optuna")
        mlflow.set_tag("run_role", "final_tuned_model")
        mlflow.set_tag("optuna_parent_run_id", parent_run_id)

        mlflow.log_params(
            {
                **best_params,
                "model_name": BEST_BASELINE_MODEL,
                "scale_pos_weight": scale_pos_weight,
                "n_trials": n_trials,
                "cv_folds": cv_folds,
                "test_size": test_size,
                "random_state": random_state,
                "n_train": len(X_train),
                "n_test": len(X_test),
            }
        )
        mlflow.log_metrics({**test_metrics, "best_cv_roc_auc": best_cv_roc_auc})

        signature = infer_signature(X_train, best_model.predict(X_train))
        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="model",
            signature=signature,
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        final_run_id = final_run.info.run_id

    return final_run_id, test_metrics


def tune_xgboost(
    feature_version: str = "v1",
    n_trials: int = DEFAULT_N_TRIALS,
    cv_folds: int = DEFAULT_CV_FOLDS,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    db_path: Path | str = DEFAULT_DB_PATH,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    artifact_location: str | None = None,
) -> TuneResult:
    """Optimiza XGBoost con Optuna, registra runs anidados y loguea un run final."""
    df = read_features(version=feature_version, db_path=db_path)
    X, y = split_features_and_target(df)
    X_train, X_test, y_train, y_test = split_train_test(
        X, y, test_size=test_size, random_state=random_state
    )

    configure_mlflow(
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        artifact_location=artifact_location,
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    parent_run_id, best_params, best_cv_roc_auc = _run_optuna_study(
        X_train=X_train,
        y_train=y_train,
        feature_version=feature_version,
        n_trials=n_trials,
        cv_folds=cv_folds,
        test_size=test_size,
        random_state=random_state,
    )
    final_run_id, test_metrics = _train_and_log_best_model(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        best_params=best_params,
        best_cv_roc_auc=best_cv_roc_auc,
        parent_run_id=parent_run_id,
        feature_version=feature_version,
        n_trials=n_trials,
        cv_folds=cv_folds,
        test_size=test_size,
        random_state=random_state,
    )

    return TuneResult(
        parent_run_id=parent_run_id,
        final_run_id=final_run_id,
        feature_version=feature_version,
        n_trials=n_trials,
        best_cv_roc_auc=best_cv_roc_auc,
        best_params=best_params,
        test_metrics=test_metrics,
    )


def _parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI para ejecutar la optimización con Optuna."""
    parser = argparse.ArgumentParser(
        description="Optimiza XGBoost con Optuna, CV estratificada y MLflow (SQLite)."
    )
    parser.add_argument(
        "--feature-version",
        default="v1",
        help="Versión de features en DuckDB (por defecto: v1).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=DEFAULT_N_TRIALS,
        help="Número de trials de Optuna (por defecto: 30).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=DEFAULT_CV_FOLDS,
        help="Número de folds para StratifiedKFold (por defecto: 5).",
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
        "--tracking-uri",
        default=get_mlflow_tracking_uri(),
        help=f"URI de MLflow (default: MLFLOW_TRACKING_URI o {MLFLOW_TRACKING_URI}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    result = tune_xgboost(
        feature_version=args.feature_version,
        n_trials=args.n_trials,
        cv_folds=args.cv_folds,
        test_size=args.test_size,
        random_state=args.random_state,
        tracking_uri=args.tracking_uri,
    )
    print(f"Run ID padre (estudio Optuna): {result.parent_run_id}")
    print(f"Run ID final (mejor modelo):   {result.final_run_id}")
    print(f"Mejor CV ROC-AUC ({result.n_trials} trials): {result.best_cv_roc_auc:.4f}")
    print("Métricas en test:")
    for metric_name, metric_value in result.test_metrics.items():
        print(f"  {metric_name}: {metric_value:.4f}")
    print("Mejores parámetros:")
    for param_name, param_value in result.best_params.items():
        print(f"  {param_name}: {param_value}")
    print(f"\nRuns guardados en: {args.tracking_uri} (experimento: '{MLFLOW_EXPERIMENT_NAME}')")
