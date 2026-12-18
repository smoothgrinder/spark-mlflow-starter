"""Shared model-training helpers for Milestone 2 (`src/02_train_model.py`, `sandbox.ipynb`).

Everything here is plain pandas / scikit-learn so the notebook and the production training
script build, evaluate and explain models in exactly the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.features import (
    CATEGORICAL_FEATURES,
    ENTITY_KEY,
    FEATURE_COLUMNS,
    TARGET_COL,
    TIMESTAMP_COL,
)

FEATURE_VIEW_NAME = "employee_churn_features"
NUMERIC_FEATURES: list[str] = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_FEATURES]

RETENTION_SAVINGS_EUR = 13_000.0  # 15,000 replacement cost avoided - 2,000 intervention cost
INTERVENTION_COST_EUR = 2_000.0

MODEL_FAMILIES = ("logistic_regression", "lightgbm")

DEFAULT_PARAMS: dict[str, dict] = {
    "logistic_regression": {"C": 0.1, "class_weight": "balanced", "max_iter": 2000},
    "lightgbm": {
        "n_estimators": 300,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
        "random_state": 42,
        "verbose": -1,
    },
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def feature_refs() -> list[str]:
    """Feast feature references for every model input column."""
    return [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLUMNS]


def load_entity_spine(entity_input) -> pd.DataFrame:
    """Labelled entity rows `(emp_id, event_timestamp, churned_within_30d)` with UTC times."""
    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_COL, TARGET_COL])
    spine[TIMESTAMP_COL] = pd.to_datetime(spine[TIMESTAMP_COL], utc=True)
    spine[TARGET_COL] = spine[TARGET_COL].astype(int)
    return spine.sort_values([ENTITY_KEY, TIMESTAMP_COL]).reset_index(drop=True)


def load_training_frame(store, entity_input) -> pd.DataFrame:
    """Point-in-time-correct training frame: entity spine joined with Feast features."""
    from src.common.feast_utils import get_historical_features_chunked

    spine = load_entity_spine(entity_input)
    frame = get_historical_features_chunked(store, spine, feature_refs())
    frame[TIMESTAMP_COL] = pd.to_datetime(frame[TIMESTAMP_COL], utc=True)
    return frame.sort_values([TIMESTAMP_COL, ENTITY_KEY]).reset_index(drop=True)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model input matrix with a stable column order and dtypes (strings + float64).

    Casting every numeric input to float64 keeps the MLflow signature tolerant of missing
    values (e.g. the NULL `enps_score` rows in the drifted T2 batch).
    """
    X = df[FEATURE_COLUMNS].copy()
    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("object").where(X[col].notna(), None)
    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce").astype("float64")
    return X


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    valid: pd.DataFrame


def temporal_split(df: pd.DataFrame, cutoff_date: str) -> TemporalSplit:
    """Train = `event_timestamp < cutoff`, validation = `event_timestamp >= cutoff` (UTC)."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    ts = pd.to_datetime(df[TIMESTAMP_COL], utc=True)
    train = df.loc[ts < cutoff].reset_index(drop=True)
    valid = df.loc[ts >= cutoff].reset_index(drop=True)
    if train.empty or valid.empty:
        raise ValueError(f"cutoff {cutoff_date} leaves an empty train or validation split")
    return TemporalSplit(train=train, valid=valid)


def split_summary(split: TemporalSplit) -> dict[str, float]:
    """Row / positive counts per split (compare against docs/SANITY_CHECKS.md)."""
    out: dict[str, float] = {}
    for name, part in (("train", split.train), ("valid", split.valid)):
        positives = part[TARGET_COL] == 1
        out[f"{name}_rows"] = len(part)
        out[f"{name}_positives"] = int(positives.sum())
        out[f"{name}_positive_rate"] = float(positives.mean())
        out[f"{name}_churned_employees"] = int(part.loc[positives, ENTITY_KEY].nunique())
    return out


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def build_pipeline(family: str, params: dict | None = None) -> Pipeline:
    """scikit-learn Pipeline: median imputation + one-hot categoricals + classifier."""
    if family not in DEFAULT_PARAMS:
        raise ValueError(f"Unknown model family {family!r}; expected one of {MODEL_FAMILIES}")
    params = {**DEFAULT_PARAMS[family], **(params or {})}
    numeric_steps: list[tuple] = [("impute", SimpleImputer(strategy="median"))]
    if family == "logistic_regression":
        from sklearn.linear_model import LogisticRegression

        numeric_steps.append(("scale", StandardScaler()))
        classifier = LogisticRegression(**params)
    elif family == "lightgbm":
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(**params)
    else:
        raise ValueError(f"Unknown model family {family!r}; expected one of {MODEL_FAMILIES}")

    preprocess = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("preprocess", preprocess), ("model", classifier)])


# --------------------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------------------
def business_profit(y_true, y_pred) -> float:
    """Business Profit (EUR) = TP * 13,000 - FP * 2,000."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR)


def best_profit_threshold(y_true, proba) -> float:
    """Decision threshold that maximises business profit on (y_true, proba).

    Evaluated exactly over every distinct score: flagging all rows with
    `proba >= t` for each candidate `t`, using cumulative TP / FP counts.
    """
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(proba, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    p_sorted, y_sorted = p[order], y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    profit = tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR
    # Only cut at the last row of a run of tied scores (`>= t` flags all ties together).
    last_of_tie = np.r_[p_sorted[1:] != p_sorted[:-1], True]
    candidates = np.flatnonzero(last_of_tie)
    if candidates.size == 0 or profit[candidates].max() <= 0:
        return 1.0  # flag nobody: no threshold makes money
    best = candidates[np.argmax(profit[candidates])]
    return float(p_sorted[best])


def evaluate(y_true, proba, threshold: float | None = None, pred=None) -> dict[str, float]:
    """Validation metrics from scores plus either a decision threshold or 0/1 predictions."""
    y = np.asarray(y_true, dtype=int)
    if pred is None:
        if threshold is None:
            raise ValueError("pass either threshold or pred")
        pred = (np.asarray(proba) >= threshold).astype(int)
    pred = np.asarray(pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y, proba)) if len(np.unique(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "business_profit_eur": business_profit(y, pred),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "flagged_rows": int(tp + fp),
    }


def threshold_tuning_split(train: pd.DataFrame, tuning_days: int) -> TemporalSplit:
    """Carve the last `tuning_days` of the training period off as a threshold-tuning window.

    The decision threshold is chosen on data the validation set never sees, so the reported
    validation profit is an honest out-of-time estimate.
    """
    ts = pd.to_datetime(train[TIMESTAMP_COL], utc=True)
    tune_start = (ts.max().floor("D") - timedelta(days=tuning_days - 1)).date().isoformat()
    return temporal_split(train, tune_start)


# --------------------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------------------
def feature_importance(pipeline: Pipeline) -> pd.Series:
    """Importance per transformed feature: |coef| (logistic) or total split gain (LightGBM)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "coef_"):
        values = np.abs(model.coef_.ravel())
    else:
        values = model.booster_.feature_importance(importance_type="gain")
    return pd.Series(values, index=names, name="importance").sort_values(ascending=False)


def plot_feature_importance(importance: pd.Series, title: str, top_n: int = 20):
    """Horizontal bar chart of the top-N features; returns the Matplotlib figure."""
    # Object-oriented Figure: no pyplot global state, works headless and in Jupyter.
    from matplotlib.figure import Figure

    top = importance.head(top_n).iloc[::-1]
    fig = Figure(figsize=(8, 0.32 * len(top) + 1.2))
    ax = fig.subplots()
    ax.barh(top.index, top.values, color="#4C72B0")
    ax.set_title(title)
    ax.set_xlabel("|coefficient| (standardised)" if "logistic" in title.lower() else "gain")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
