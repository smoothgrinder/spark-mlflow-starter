"""Tests for Milestone 3 batch inference (`src/03_batch_inference.py`)."""

from __future__ import annotations

import ast
import importlib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pyspark")
mlflow = pytest.importorskip("mlflow")

from mlflow.models import infer_signature  # noqa: E402

from src.common.features import (  # noqa: E402
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    ROLLING_FEATURES,
    add_rolling_features,
)

inference = importlib.import_module("src.03_batch_inference")

REPO_ROOT = Path(__file__).resolve().parent.parent
START = datetime(2026, 1, 1, tzinfo=timezone.utc)
RAW_NUMERIC = [
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]


@pytest.fixture()
def spark():
    from src.common.spark_session import get_spark_session

    # Function-scoped: `run()` stops the active session, getOrCreate() then builds a new one.
    return get_spark_session("test-batch-inference", master="local[1]", shuffle_partitions=1)


def _raw(n_days: int, n_emp: int = 3, start: datetime = START, seed: int = 0) -> pd.DataFrame:
    """Raw daily snapshots with the same columns as the T0/T1/T2 Parquets."""
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(n_emp):
        for d in range(n_days):
            rows.append(
                {
                    "emp_id": f"EMP_{e:04d}",
                    "event_timestamp": start + timedelta(days=d),
                    "department": ["Engineering", "Data", "Sales"][e % 3],
                    "seniority_level": ["Junior", "Senior"][e % 2],
                    "work_mode": "Hybrid",
                    **{col: float(rng.uniform(0, 10)) for col in RAW_NUMERIC},
                    "is_weekend_work": int(rng.integers(0, 2)),
                }
            )
    return pd.DataFrame(rows)


def _sorted(df: pd.DataFrame) -> pd.DataFrame:
    return df.sort_values(["emp_id", "event_timestamp"]).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Decoupling
# --------------------------------------------------------------------------------------
def test_inference_does_not_import_training_code() -> None:
    tree = ast.parse((REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
    assert not any("train" in name for name in imported), imported
    assert not any(name.startswith(("sklearn", "lightgbm")) for name in imported), imported


# --------------------------------------------------------------------------------------
# Rolling features with history warm-up
# --------------------------------------------------------------------------------------
def test_history_warmup_matches_features_on_contiguous_data(spark) -> None:
    full = _raw(n_days=50)
    cutoff = START + timedelta(days=40)
    history = full[full["event_timestamp"] < cutoff].assign(churned_within_30d=0)
    batch = full[full["event_timestamp"] >= cutoff]

    out = inference.build_batch_features(
        spark.createDataFrame(batch), spark.createDataFrame(history)
    ).toPandas()
    expected = add_rolling_features(spark.createDataFrame(full)).toPandas()
    expected = expected[expected["event_timestamp"] >= cutoff.replace(tzinfo=None)]

    out, expected = _sorted(out), _sorted(expected)
    assert len(out) == len(batch)  # history rows are dropped again
    assert list(out.columns) == list(batch.columns) + ROLLING_FEATURES
    assert "churned_within_30d" not in out.columns
    for col in ROLLING_FEATURES:
        assert np.allclose(out[col], expected[col]), col


def test_without_history_windows_start_cold(spark) -> None:
    batch = _raw(n_days=5, n_emp=1)
    out = _sorted(inference.build_batch_features(spark.createDataFrame(batch)).toPandas())
    assert out.loc[0, "avg_daily_hours_30d"] == pytest.approx(batch["daily_hours"].iloc[0])


def test_select_history_uses_calendar_lookback(spark) -> None:
    history = spark.createDataFrame(_raw(n_days=60))  # Jan 1 .. Mar 1
    just_after = START + timedelta(days=60)
    picked = inference.select_history(history, just_after.replace(tzinfo=None)).toPandas()
    assert picked["event_timestamp"].dt.normalize().nunique() == inference.HISTORY_LOOKBACK_DAYS
    assert picked["event_timestamp"].max() < just_after.replace(tzinfo=None)

    # A batch a month after the history ends (like T2 vs T0) gets no stale warm-up rows.
    gap = START + timedelta(days=100)
    assert inference.select_history(history, gap.replace(tzinfo=None)).count() == 0


# --------------------------------------------------------------------------------------
# Signature alignment & scoring
# --------------------------------------------------------------------------------------
class _ToyChurnModel(mlflow.pyfunc.PythonModel):
    """Stand-in for the registered pyfunc: proba from eNPS, NaN-safe, threshold 0.5."""

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        enps = model_input["enps_score"].fillna(5.0)
        proba = (1.0 - enps / 10.0).clip(0.0, 1.0).astype("float64")
        return pd.DataFrame(
            {"prediction": (proba >= 0.5).astype("int64"), "prediction_proba": proba},
            index=model_input.index,
        )


def _model_input_example() -> pd.DataFrame:
    rng = np.random.default_rng(1)
    X = pd.DataFrame({col: rng.uniform(0, 10, 4) for col in FEATURE_COLUMNS})
    for col in CATEGORICAL_FEATURES:
        X[col] = pd.Series(["A", "B", "A", "B"], dtype=object)
    return X


def test_align_to_signature_orders_casts_and_keeps_nulls() -> None:
    example = _model_input_example()
    schema = infer_signature(example).inputs

    batch = example.iloc[:, ::-1].assign(extra=1)
    batch["overtime_days_7d"] = [1, 2, 3, 4]  # Spark hands back int64 counts
    batch.loc[0, "enps_score"] = None
    X = inference.align_to_signature(batch, schema)

    assert list(X.columns) == FEATURE_COLUMNS
    assert X["overtime_days_7d"].dtype == "float64"
    assert np.isnan(X.loc[0, "enps_score"])
    assert X["department"].dtype == object

    with pytest.raises(ValueError, match="avg_daily_hours_7d"):
        inference.align_to_signature(batch.drop(columns="avg_daily_hours_7d"), schema)


def test_resolve_model_version_from_numeric_uri() -> None:
    assert inference.resolve_model_version("models:/corptech_employee_churn/3") == "3"
    assert inference.resolve_model_version("runs:/abc/model") == "unknown"


# --------------------------------------------------------------------------------------
# End to end: Registry alias -> scored Parquet
# --------------------------------------------------------------------------------------
@pytest.fixture()
def registered_toy_model(tmp_path, monkeypatch) -> str:
    """Register the toy pyfunc in a throwaway sqlite registry with a @champion alias."""
    from mlflow import MlflowClient

    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    previous_uri = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)

    exp_id = mlflow.create_experiment("m3-test", artifact_location=(tmp_path / "art").as_uri())
    example = _model_input_example()
    model = _ToyChurnModel()
    with mlflow.start_run(experiment_id=exp_id):
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=infer_signature(example, model.predict(None, example)),
            pip_requirements=[],
            registered_model_name="toy_churn",
        )
    MlflowClient().set_registered_model_alias(
        "toy_churn", "champion", info.registered_model_version
    )
    yield "models:/toy_churn@champion"
    mlflow.set_tracking_uri(previous_uri)


def test_run_scores_batch_with_null_enps(tmp_path, registered_toy_model, spark) -> None:
    history = _raw(n_days=40, n_emp=4).assign(churned_within_30d=0)
    batch = _raw(n_days=10, n_emp=4, start=START + timedelta(days=40), seed=1)
    batch.loc[batch.sample(frac=0.15, random_state=0).index, "enps_score"] = np.nan
    history_path, input_path = tmp_path / "history.parquet", tmp_path / "batch.parquet"
    # Spark 3.5 cannot read nanosecond timestamps: write microseconds like the seeder does.
    history.to_parquet(history_path, index=False, coerce_timestamps="us")
    batch.to_parquet(input_path, index=False, coerce_timestamps="us")
    output_path = tmp_path / "out" / "predictions.parquet"

    inference.run(
        input_path=input_path,
        output_path=output_path,
        batch_name="T2_drift",
        model_uri=registered_toy_model,
        history_path=history_path,
    )

    out = pd.read_parquet(output_path)
    assert len(out) == len(batch)
    for col in ["emp_id", "event_timestamp", "daily_hours", "enps_score", *ROLLING_FEATURES]:
        assert col in out.columns
    assert out["prediction"].dtype == "int64"
    assert set(out["prediction"].unique()) <= {0, 1}
    assert out["prediction_proba"].between(0, 1).all()
    assert out[["prediction", "prediction_proba"]].notna().all().all()
    assert out["enps_score"].isna().sum() == batch["enps_score"].isna().sum()
    assert (out["batch_name"] == "T2_drift").all()
    assert (out["model_uri"] == registered_toy_model).all()
    assert (out["model_version"] == "1").all()
    # Warm-up applied: day-1 30d averages span 30 snapshots, not just the batch's first day.
    first_day = out[out["event_timestamp"] == out["event_timestamp"].min()]
    assert (first_day["avg_daily_hours_30d"] != first_day["daily_hours"]).all()
