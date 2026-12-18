"""Milestone 2 tests: model pipelines, evaluation, pyfunc wrapper and the promotion flow."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm")
mlflow = pytest.importorskip("mlflow")

from src.common.churn_model import ChurnModel, prepare_features  # noqa: E402
from src.common.features import HISTORY_DAYS_COLUMN  # noqa: E402
from src.common.training import (  # noqa: E402
    CANDIDATES,
    CATEGORICAL_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
    evaluate,
    feature_importance,
    keep_full_history,
    to_xy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _frame(n_emp: int = 60, days: int = 150, seed: int = 0) -> pd.DataFrame:
    """Daily panel where low eNPS and long hours raise the churn label."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for e in range(n_emp):
        unhappy = e % 4 == 0
        for d in range(days):
            row = {c: rng.normal() for c in NUMERIC_FEATURES}
            row["enps_score"] = rng.normal(2 if unhappy else 7, 1)
            row["avg_daily_hours_30d"] = rng.normal(10 if unhappy else 8, 0.5)
            row["overtime_days_7d"] = int(rng.integers(0, 7))  # int, like Feast/Spark
            row.update(
                emp_id=f"EMP_{e:04d}",
                event_timestamp=start + pd.Timedelta(days=d),
                department=["Data", "Sales", "Finance"][e % 3],
                seniority_level=["Junior", "Senior"][e % 2],
                work_mode="Hybrid",
                **{HISTORY_DAYS_COLUMN: min(d + 1, 30)},
                **{TARGET_COLUMN: int(unhappy and rng.random() < 0.4)},
            )
            rows.append(row)
    return pd.DataFrame(rows)


def test_model_features_are_engineered_profile_and_categorical() -> None:
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES)) == 22
    assert set(CATEGORICAL_FEATURES) == {"department", "seniority_level", "work_mode"}
    assert TARGET_COLUMN not in MODEL_FEATURES
    assert HISTORY_DAYS_COLUMN not in MODEL_FEATURES


def test_feature_lists_match_feast_view() -> None:
    pytest.importorskip("feast")
    from feature_repo.features import employee_churn_features

    feast_fields = {f.name for f in employee_churn_features.schema}
    assert set(MODEL_FEATURES) <= feast_fields


def test_keep_full_history_drops_warm_up_rows() -> None:
    df = _frame(n_emp=2, days=40)
    kept = keep_full_history(df)
    assert (kept[HISTORY_DAYS_COLUMN] == 30).all()
    assert len(kept) == 2 * (40 - 29)


def test_prepare_features_fixes_order_and_dtypes() -> None:
    df = _frame(n_emp=2, days=3)
    df.loc[0, "enps_score"] = None
    X = prepare_features(df, NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    assert list(X.columns) == list(MODEL_FEATURES)
    assert all(X[c].dtype == "float64" for c in NUMERIC_FEATURES)
    assert X["overtime_days_7d"].dtype == "float64"
    assert np.isnan(X.loc[0, "enps_score"])

    with pytest.raises(KeyError, match="enps_score"):
        prepare_features(df.drop(columns="enps_score"), NUMERIC_FEATURES, CATEGORICAL_FEATURES)


@pytest.mark.parametrize("name", list(CANDIDATES))
def test_candidates_learn_signal_and_survive_missing_values(name: str) -> None:
    df = keep_full_history(_frame())
    X, y = to_xy(df)
    pipeline = CANDIDATES[name]().fit(X, y)

    X_missing = X.copy()
    X_missing.loc[X_missing.sample(frac=0.15, random_state=0).index, "enps_score"] = np.nan
    proba = pipeline.predict_proba(X_missing)[:, 1]
    assert np.all((proba >= 0) & (proba <= 1))
    assert evaluate(y, pipeline.predict_proba(X)[:, 1])["roc_auc"] > 0.8

    importance = feature_importance(pipeline)
    assert importance.is_monotonic_decreasing
    assert "enps_score" in importance.index
    assert any(i.startswith("department_") for i in importance.index)


def test_evaluate_reports_profit_at_the_chosen_threshold() -> None:
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.6, 0.7, 0.9])
    m = evaluate(y, proba)
    assert m["threshold"] == pytest.approx(0.7)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 0, 0)
    assert m["business_profit_eur"] == 26_000
    assert m["f1"] == 1.0

    fixed = evaluate(y, proba, threshold=0.5)
    assert fixed["business_profit_eur"] == 2 * 13_000 - 1 * 2_000


def test_churn_model_returns_prediction_and_probability() -> None:
    df = keep_full_history(_frame(n_emp=20, days=60))
    X, y = to_xy(df)
    pipeline = CANDIDATES["logistic_regression"]().fit(X, y)
    model = ChurnModel(pipeline, 0.5, NUMERIC_FEATURES, CATEGORICAL_FEATURES)

    out = model.predict(None, df)  # extra columns (label, emp_id, ...) are ignored
    assert list(out.columns) == ["prediction", "prediction_proba"]
    assert out["prediction"].dtype == "int32"
    assert ((out["prediction_proba"] >= 0.5) == (out["prediction"] == 1)).all()


def test_train_and_register_promotes_first_model_and_keeps_it_on_a_tie(
    tmp_path: Path,
) -> None:
    train_mod = importlib.import_module("src.02_train_model")
    frame = keep_full_history(_frame(n_emp=40, days=150))
    previous_uri = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    # Keep run artifacts in tmp_path too; the default is ./mlruns in the working directory.
    mlflow.create_experiment("test-train", artifact_location=(tmp_path / "artifacts").as_uri())
    kwargs = {
        "experiment_name": "test-train",
        "model_name": "test_churn",
        "champion_alias": "champion",
        "cutoff_date": "2026-04-15",
        "embargo_days": 30,
        "code_paths": [str(REPO_ROOT / "src")],
    }
    try:
        results, best, promoted = train_mod.train_and_register(frame, **kwargs)
        assert {r.name for r in results} == set(CANDIDATES)
        assert promoted

        client = mlflow.MlflowClient()
        version = client.get_model_version_by_alias("test_churn", "champion")
        assert version.tags["model_family"] == best.name
        run = client.get_run(best.run_id)
        assert run.data.tags["promotion_decision"] == "promoted"
        assert {"roc_auc", "f1", "business_profit_eur", "threshold"} <= set(run.data.metrics)
        artifacts = {a.path for a in client.list_artifacts(best.run_id)}
        assert "feature_importance.png" in artifacts

        champion = mlflow.pyfunc.load_model("models:/test_churn@champion")
        X, _ = to_xy(frame.head(50))
        scored = champion.predict(X)
        assert list(scored.columns) == ["prediction", "prediction_proba"]

        # Same data again: identical challenger, a tie keeps the current champion.
        _, best2, promoted2 = train_mod.train_and_register(frame, **kwargs)
        assert not promoted2
        assert client.get_run(best2.run_id).data.tags["promotion_decision"] == "rejected"
        assert str(client.get_model_version_by_alias("test_churn", "champion").version) == "1"
    finally:
        mlflow.set_tracking_uri(previous_uri)
