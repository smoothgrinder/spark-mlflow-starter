"""Model building, evaluation and MLflow logging for Milestone 2.

Shared by `src/02_train_model.py` and `notebooks/sandbox.ipynb`, so the notebook
experiments and the production training run use exactly the same code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.churn_model import ChurnModel, prepare_features
from src.common.features import ENGINEERED_FEATURE_COLUMNS, HISTORY_DAYS_COLUMN
from src.common.model_eval import (
    PRIMARY_METRIC,
    business_profit_eur,
    select_profit_threshold,
)

TARGET_COLUMN = "churned_within_30d"
FULL_WINDOW_DAYS = 30
RANDOM_STATE = 42

CATEGORICAL_FEATURES: tuple[str, ...] = ("department", "seniority_level", "work_mode")
PROFILE_NUMERIC_FEATURES: tuple[str, ...] = (
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
)
NUMERIC_FEATURES: tuple[str, ...] = (*ENGINEERED_FEATURE_COLUMNS, *PROFILE_NUMERIC_FEATURES)
MODEL_FEATURES: tuple[str, ...] = (*NUMERIC_FEATURES, *CATEGORICAL_FEATURES)
# Columns pulled from Feast: model inputs + the history counter used to filter rows.
FEAST_FEATURES: tuple[str, ...] = (*MODEL_FEATURES, HISTORY_DAYS_COLUMN)


def _preprocessor(scale_numeric: bool) -> ColumnTransformer:
    numeric_steps: list[tuple[str, object]] = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))
    return ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def build_logreg(**overrides) -> Pipeline:
    """Baseline: scaled linear model with balanced class weights."""
    params = {
        "C": 0.1,
        "class_weight": "balanced",
        "max_iter": 2_000,
        "random_state": RANDOM_STATE,
    }
    params.update(overrides)
    return Pipeline(
        [("prep", _preprocessor(scale_numeric=True)), ("model", LogisticRegression(**params))]
    )


def build_lightgbm(**overrides) -> Pipeline:
    """Challenger: small, strongly regularised gradient-boosted trees.

    Daily rows of one employee are almost identical, so leaves need many rows
    (`min_child_samples`) to avoid memorising individual leavers.
    """
    params = {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    params.update(overrides)
    return Pipeline(
        [("prep", _preprocessor(scale_numeric=False)), ("model", LGBMClassifier(**params))]
    )


CANDIDATES: dict[str, Callable[..., Pipeline]] = {
    "logistic_regression": build_logreg,
    "lightgbm": build_lightgbm,
}


def keep_full_history(df: pd.DataFrame) -> pd.DataFrame:
    """Rows whose 30-day features cover a complete 30-day window (see docs 2.1)."""
    return df.loc[df[HISTORY_DAYS_COLUMN] >= FULL_WINDOW_DAYS].copy()


def to_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    X = prepare_features(df, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    y = df[TARGET_COLUMN].to_numpy(dtype=int)
    return X, y


def metrics_from_predictions(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray) -> dict:
    """Ranking metrics from probabilities, decision metrics from 0/1 predictions."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    both_classes = len(np.unique(y_true)) == 2
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, proba)) if both_classes else float("nan"),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        PRIMARY_METRIC: float(business_profit_eur(y_true, y_pred)),
        "flagged_share": float(y_pred.mean()) if len(y_pred) else 0.0,
        "tp": float(np.sum((y_pred == 1) & (y_true == 1))),
        "fp": float(np.sum((y_pred == 1) & (y_true == 0))),
        "fn": float(np.sum((y_pred == 0) & (y_true == 1))),
    }


def evaluate(y_true: np.ndarray, proba: np.ndarray, threshold: float | None = None) -> dict:
    """Validation metrics. If `threshold` is None, the profit-optimal one is chosen here.

    Choosing the threshold on the validation rows makes the profit optimistic. Both
    candidates (and the re-scored champion's threshold) get the same treatment, so the
    comparison is still fair; see docs/architecture.md section 3.
    """
    if threshold is None:
        threshold = select_profit_threshold(y_true, proba).threshold
    y_pred = (np.asarray(proba) >= threshold).astype(int)
    return {**metrics_from_predictions(y_true, y_pred, proba), "threshold": float(threshold)}


def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Importance per input column after one-hot encoding, largest first.

    LightGBM: total split gain. Logistic regression: |coefficient| on standardised
    inputs, so the scales are comparable between features.
    """
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if isinstance(model, LGBMClassifier):
        values = model.booster_.feature_importance(importance_type="gain")
    else:
        values = np.abs(model.coef_.ravel())
    return pd.Series(values, index=names, dtype=float).sort_values(ascending=False)


def importance_figure(importance: pd.Series, title: str, top_n: int = 20) -> Figure:
    """Horizontal bar chart of the top features (no pyplot, so no display backend needed)."""
    top = importance.head(top_n).iloc[::-1]
    fig = Figure(figsize=(8, max(3.0, 0.32 * len(top) + 1)))
    ax = fig.add_subplot()
    ax.barh(top.index, top.to_numpy(), color="#3b6ea5")
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    return fig


@dataclass(frozen=True)
class CandidateResult:
    name: str
    run_id: str
    model_uri: str
    metrics: Mapping[str, float]


def _simple_params(estimator) -> dict[str, object]:
    return {
        k: v
        for k, v in estimator.get_params().items()
        if isinstance(v, (int, float, str, bool)) or v is None
    }


def train_and_log_candidate(
    name: str,
    pipeline: Pipeline,
    train: pd.DataFrame,
    val: pd.DataFrame,
    split_params: Mapping[str, object],
    pip_requirements: list[str] | None = None,
    code_paths: list[str] | None = None,
) -> CandidateResult:
    """Fit one candidate, log params/metrics/plot/model to the active MLflow experiment."""
    import mlflow
    from mlflow.models import infer_signature

    X_train, y_train = to_xy(train)
    X_val, y_val = to_xy(val)

    with mlflow.start_run(run_name=name) as run:
        pipeline.fit(X_train, y_train)
        proba = pipeline.predict_proba(X_val)[:, 1]
        metrics = evaluate(y_val, proba)

        model_params = {f"model.{k}": v for k, v in _simple_params(pipeline[-1]).items()}
        mlflow.log_params(
            {
                "model_family": name,
                **split_params,
                "train_rows": len(train),
                "train_positives": int(y_train.sum()),
                "train_churned_employees": int(train.loc[y_train == 1, "emp_id"].nunique()),
                "val_rows": len(val),
                "val_positives": int(y_val.sum()),
                "val_churned_employees": int(val.loc[y_val == 1, "emp_id"].nunique()),
                "n_features": len(MODEL_FEATURES),
                **model_params,
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_dict(
            {"numeric": list(NUMERIC_FEATURES), "categorical": list(CATEGORICAL_FEATURES)},
            "features.json",
        )

        importance = feature_importance(pipeline)
        fig = importance_figure(importance, f"{name}: feature importance")
        mlflow.log_figure(fig, "feature_importance.png")
        mlflow.log_text(importance.to_csv(header=["importance"]), "feature_importance.csv")

        wrapped = ChurnModel(pipeline, metrics["threshold"], NUMERIC_FEATURES, CATEGORICAL_FEATURES)
        example = X_val.head(5)
        signature = infer_signature(example, wrapped.predict(None, example))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=wrapped,
            signature=signature,
            input_example=example,
            pip_requirements=pip_requirements,
            code_paths=code_paths,
        )
        mlflow.set_tags({"model_family": name, "threshold_chosen_on": "validation"})

    return CandidateResult(
        name=name, run_id=run.info.run_id, model_uri=info.model_uri, metrics=metrics
    )


def pick_best(results: list[CandidateResult]) -> CandidateResult:
    """Highest business profit; ROC-AUC breaks ties."""
    if not results:
        raise ValueError("no candidates were trained")

    def key(r: CandidateResult) -> tuple[float, float]:
        auc = r.metrics.get("roc_auc", float("nan"))
        return (r.metrics[PRIMARY_METRIC], auc if np.isfinite(auc) else -1.0)

    return max(results, key=key)
