"""Unit tests for the Milestone 2 training helpers and the pyfunc model wrapper."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")

from src.common.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    TARGET_COL,
)
from src.common.training import (  # noqa: E402
    NUMERIC_FEATURES,
    best_profit_threshold,
    build_pipeline,
    business_profit,
    evaluate,
    feature_importance,
    prepare_features,
    temporal_split,
    threshold_tuning_split,
)


def _frame(n_days: int = 60, n_emp: int = 20, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily snapshots where low eNPS + long hours drive churn."""
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for e in range(n_emp):
        for d in range(n_days):
            enps = float(rng.integers(0, 11))
            hours = float(rng.uniform(4, 12))
            rows.append(
                {
                    "emp_id": f"EMP_{e:04d}",
                    "event_timestamp": start + timedelta(days=d),
                    "department": ["Engineering", "Data", "Sales"][e % 3],
                    "seniority_level": ["Junior", "Senior"][e % 2],
                    "work_mode": "Hybrid",
                    **{col: float(rng.normal()) for col in NUMERIC_FEATURES},
                    "enps_score": enps,
                    "daily_hours": hours,
                    TARGET_COL: int(enps <= 2 and hours > 9),
                }
            )
    return pd.DataFrame(rows)


def test_business_profit_formula() -> None:
    y_true = [1, 1, 0, 0, 0, 1]
    y_pred = [1, 0, 1, 1, 0, 1]  # TP=2, FP=2
    assert business_profit(y_true, y_pred) == 2 * 13_000 - 2 * 2_000


def test_temporal_split_is_strictly_chronological() -> None:
    df = _frame(n_days=30)
    split = temporal_split(df, "2026-01-20")
    cutoff = pd.Timestamp("2026-01-20", tz="UTC")
    assert split.train["event_timestamp"].max() < cutoff
    assert split.valid["event_timestamp"].min() >= cutoff
    assert len(split.train) + len(split.valid) == len(df)


def test_temporal_split_rejects_empty_side() -> None:
    with pytest.raises(ValueError):
        temporal_split(_frame(n_days=10), "2030-01-01")


def test_threshold_tuning_window_is_last_days_of_train() -> None:
    split = temporal_split(_frame(n_days=60), "2026-02-15")
    tuning = threshold_tuning_split(split.train, tuning_days=7)
    days = tuning.valid["event_timestamp"].dt.normalize().nunique()
    assert days == 7
    assert tuning.valid["event_timestamp"].max() == split.train["event_timestamp"].max()
    assert tuning.train["event_timestamp"].max() < tuning.valid["event_timestamp"].min()


def test_best_profit_threshold_maximises_profit() -> None:
    y = np.array([1, 0, 1, 0, 0, 0, 1, 0])
    p = np.array([0.95, 0.9, 0.8, 0.4, 0.3, 0.2, 0.1, 0.05])
    t = best_profit_threshold(y, p)
    best = business_profit(y, (p >= t).astype(int))
    for cand in np.unique(p):
        assert business_profit(y, (p >= cand).astype(int)) <= best
    assert t == pytest.approx(0.1)  # 3 TP, 4 FP = 31,000 beats every other cut


def test_best_profit_threshold_flags_nobody_when_unprofitable() -> None:
    y = np.zeros(5, dtype=int)
    assert best_profit_threshold(y, np.linspace(0.1, 0.9, 5)) == 1.0


def test_evaluate_accepts_threshold_or_predictions() -> None:
    y = [1, 0, 1, 0]
    p = [0.9, 0.6, 0.4, 0.1]
    by_threshold = evaluate(y, p, threshold=0.5)
    by_pred = evaluate(y, p, pred=[1, 1, 0, 0])
    assert by_threshold == by_pred
    assert by_threshold["tp"] == 1 and by_threshold["fp"] == 1
    assert by_threshold["roc_auc"] == pytest.approx(0.75)


def test_prepare_features_orders_columns_and_casts_numeric() -> None:
    df = _frame(n_days=2, n_emp=2)
    df["overtime_days_7d"] = df["overtime_days_7d"].round().astype("int64")
    X = prepare_features(df.iloc[:, ::-1])
    assert list(X.columns) == FEATURE_COLUMNS
    assert all(X[c].dtype == "float64" for c in NUMERIC_FEATURES)
    assert all(X[c].dtype == object for c in CATEGORICAL_FEATURES)


@pytest.mark.parametrize("family", ["logistic_regression", "lightgbm"])
def test_pipeline_learns_signal_and_tolerates_missing_enps(family: str) -> None:
    if family == "lightgbm":
        pytest.importorskip("lightgbm")
    split = temporal_split(_frame(), "2026-02-15")
    params = {"n_estimators": 50, "min_child_samples": 5} if family == "lightgbm" else None
    pipe = build_pipeline(family, params).fit(
        prepare_features(split.train), split.train[TARGET_COL]
    )

    X_valid = prepare_features(split.valid)
    proba = pipe.predict_proba(X_valid)[:, 1]
    assert evaluate(split.valid[TARGET_COL], proba, threshold=0.5)["roc_auc"] > 0.8

    # T2 ships 15% NULL eNPS and may contain unseen categories: scoring must not crash.
    X_valid.loc[X_valid.sample(frac=0.15, random_state=0).index, "enps_score"] = np.nan
    X_valid.loc[X_valid.index[:3], "department"] = "Brand_New_Department"
    proba_drift = pipe.predict_proba(X_valid)[:, 1]
    assert np.isfinite(proba_drift).all()

    importance = feature_importance(pipe)
    assert importance.index[0] in {"enps_score", "daily_hours"}


def test_unknown_family_raises() -> None:
    with pytest.raises(ValueError):
        build_pipeline("random_forest")


def test_churn_classifier_outputs_prediction_and_proba() -> None:
    pytest.importorskip("mlflow")
    from src.common.churn_model import ChurnClassifier

    split = temporal_split(_frame(), "2026-02-15")
    pipe = build_pipeline("logistic_regression").fit(
        prepare_features(split.train), split.train[TARGET_COL]
    )
    model = ChurnClassifier(pipe, threshold=0.7, feature_columns=FEATURE_COLUMNS)
    X = prepare_features(split.valid)
    out = model.predict(None, X.assign(extra_column=1))  # extra columns are ignored
    assert list(out.columns) == ["prediction", "prediction_proba"]
    assert out["prediction_proba"].between(0, 1).all()
    assert (out["prediction"] == (out["prediction_proba"] >= 0.7).astype(int)).all()
