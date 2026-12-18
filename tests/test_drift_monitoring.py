"""Tests for Milestone 4 drift monitoring (`src/04_drift_monitoring.py`)."""

from __future__ import annotations

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("evidently")
pytest.importorskip("prometheus_client")

from src.common.config import (  # noqa: E402
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
)

drift = importlib.import_module("src.04_drift_monitoring")


def _frame(n: int = 3000, seed: int = 0, with_proba: bool = True) -> pd.DataFrame:
    """Rows with the 16 raw monitored columns (+ predictions), like the scored Parquets."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "emp_id": [f"EMP_{i % 300:04d}" for i in range(n)],
            "department": rng.choice(["Engineering", "Data", "Sales"], n),
            "seniority_level": rng.choice(["Junior", "Mid", "Senior"], n),
            "work_mode": rng.choice(["Remote", "Hybrid", "Onsite"], n),
            "is_weekend_work": rng.integers(0, 2, n).astype("int32"),
            "hourly_rate_eur": rng.normal(60, 15, n),
            "compa_ratio": rng.normal(1.0, 0.1, n),
            "tenure_years": rng.uniform(0, 10, n),
            "months_since_promotion": rng.uniform(0, 36, n),
            "distance_km": rng.uniform(0, 40, n),
            "daily_hours": rng.normal(5.5, 1.5, n).clip(0, 14),
            "billable_ratio": rng.uniform(0.4, 1.0, n),
            "enps_score": rng.integers(0, 11, n).astype("float64"),
            "work_life_balance": rng.integers(1, 6, n).astype("float64"),
            "compensation_fairness": rng.integers(1, 6, n).astype("float64"),
            "manager_support": rng.integers(1, 6, n).astype("float64"),
            "career_growth": rng.integers(1, 6, n).astype("float64"),
        }
    )
    if with_proba:
        df["prediction_proba"] = rng.beta(1, 12, n)
        df["prediction"] = (df["prediction_proba"] > 0.3).astype("int64")
        df["model_uri"] = "models:/corptech_employee_churn@champion"
        df["model_version"] = "7"
    return df


def _drifted(seed: int = 1) -> pd.DataFrame:
    """T2-like batch: +40% daily_hours and 15% NULL enps_score."""
    cur = _frame(seed=seed)
    cur["daily_hours"] *= 1.4
    cur.loc[cur.sample(frac=0.15, random_state=0).index, "enps_score"] = np.nan
    return cur


def _write(tmp_path: Path, name: str, df: pd.DataFrame) -> Path:
    path = tmp_path / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def _summary(**overrides) -> object:
    base = dict(
        batch_name="T",
        monitored_columns=["daily_hours", "tenure_years"],
        drifted_columns=[],
        drifted_features_share=0.0,
        feature_psi={"daily_hours": 0.01, "tenure_years": 0.01},
        prediction_drift_score=0.0,
        missing_ratios={"enps_score": 0.0},
        daily_hours_mean=5.5,
        mean_predicted_prob=0.07,
    )
    base.update(overrides)
    return drift.DriftSummary(**base)


# --------------------------------------------------------------------------------------
# Decision rule
# --------------------------------------------------------------------------------------
def test_decide_drift_quiet_batch_is_stable() -> None:
    assert drift.decide_drift(_summary()) == (False, [])


@pytest.mark.parametrize(
    "overrides",
    [
        {"drifted_features_share": 0.3},
        {"prediction_drift_score": 0.2},
        {"feature_psi": {"daily_hours": 4.4, "tenure_years": 0.01}},
    ],
)
def test_decide_drift_fires_on_each_trigger(overrides: dict) -> None:
    detected, reasons = drift.decide_drift(_summary(**overrides))
    assert detected
    assert len(reasons) == 1


def test_calendar_features_alone_do_not_fire() -> None:
    summary = _summary(feature_psi={"tenure_years": 0.9, "months_since_promotion": 0.7})
    assert drift.decide_drift(summary) == (False, [])


def test_column_psi_reads_value_drift_metrics_and_zeroes_nan() -> None:
    result = {
        "metrics": [
            {"config": {"type": "evidently:metric_v2:DriftedColumnsCount"}, "value": {}},
            {"config": {"type": "evidently:metric_v2:ValueDrift", "column": "a"}, "value": 0.3},
            {
                "config": {"type": "evidently:metric_v2:ValueDrift", "column": "b"},
                "value": float("nan"),
            },
        ]
    }
    assert drift.column_psi(result) == {"a": 0.3, "b": 0.0}


def test_monitored_columns_add_prediction_only_when_both_frames_have_it() -> None:
    scored, raw = _frame(n=10), _frame(n=10, with_proba=False)
    assert drift.monitored_columns(scored, scored)[-1] == "prediction_proba"
    assert len(drift.monitored_columns(scored, scored)) == 17
    assert drift.monitored_columns(raw, scored) == drift.MONITORED_COLUMNS
    with pytest.raises(ValueError, match="daily_hours"):
        drift.monitored_columns(scored, scored.drop(columns="daily_hours"))


def test_model_lineage_from_scored_batch() -> None:
    assert drift.model_lineage(_frame(n=5), "fallback") == ("corptech_employee_churn", "7")
    assert drift.model_lineage(_frame(n=5, with_proba=False), "fallback") == (
        "fallback",
        "unknown",
    )


# --------------------------------------------------------------------------------------
# Evidently end to end (no sinks)
# --------------------------------------------------------------------------------------
def test_stable_batch_has_low_psi_and_no_alert(tmp_path) -> None:
    ref, cur = _write(tmp_path, "ref", _frame(seed=0)), _write(tmp_path, "cur", _frame(seed=1))
    html = tmp_path / "reports" / "drift_T1.html"

    summary = drift.run(ref, cur, "T1_normal", html_report_path=html, publish=False)

    assert html.exists() and html.stat().st_size > 0
    assert not summary.dataset_drift_detected
    assert summary.drifted_columns == []
    assert summary.max_feature_psi < drift.COLUMN_PSI_THRESHOLD
    assert summary.prediction_drift_score < drift.PREDICTION_PSI_THRESHOLD
    assert summary.enps_missing_ratio == 0.0
    assert set(summary.feature_psi) == set(drift.MONITORED_COLUMNS)


def test_drifted_batch_flags_daily_hours_and_enps_nulls(tmp_path) -> None:
    ref, cur = _write(tmp_path, "ref", _frame(seed=0)), _write(tmp_path, "cur", _drifted())

    summary = drift.run(ref, cur, "T2_drift", publish=False)

    assert summary.dataset_drift_detected
    assert "daily_hours" in summary.drifted_columns
    assert summary.feature_psi["daily_hours"] >= drift.SEVERE_FEATURE_PSI
    assert summary.max_feature_psi == summary.feature_psi["daily_hours"]
    assert any(r.startswith("daily_hours PSI") for r in summary.drift_reasons)
    assert summary.enps_missing_ratio == pytest.approx(0.15, abs=1e-3)
    assert summary.daily_hours_mean > 7.0


def test_raw_reference_skips_prediction_drift(tmp_path) -> None:
    ref = _write(tmp_path, "ref", _frame(seed=0, with_proba=False))
    cur = _write(tmp_path, "cur", _frame(seed=1))

    summary = drift.run(ref, cur, "T1_normal", publish=False)

    assert "prediction_proba" not in summary.monitored_columns
    assert summary.prediction_drift_score == 0.0
    assert summary.mean_predicted_prob > 0.0


# --------------------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------------------
def test_registry_exposes_grafana_metric_names() -> None:
    summary = _summary(
        dataset_drift_detected=True,
        drifted_features_share=0.25,
        prediction_drift_score=0.13,
        missing_ratios={"enps_score": 0.15, "daily_hours": 0.0},
    )
    registry = drift.build_registry(summary)

    assert registry.get_sample_value(METRIC_DATASET_DRIFT_DETECTED) == 1.0
    assert registry.get_sample_value(METRIC_DATASET_DRIFT_SHARE) == 0.25
    assert registry.get_sample_value(METRIC_PREDICTION_DRIFT_SCORE) == 0.13
    assert registry.get_sample_value(METRIC_MEAN_PREDICTED_PROB) == 0.07
    assert registry.get_sample_value(METRIC_DATA_DRIFT_PSI, {"feature": "daily_hours"}) == 0.01
    assert registry.get_sample_value(METRIC_MISSING_VALUE_RATIO, {"feature": "enps_score"}) == 0.15


def test_push_metrics_uses_job_and_batch_grouping_key(monkeypatch) -> None:
    import prometheus_client

    calls = []
    monkeypatch.setattr(
        prometheus_client, "push_to_gateway", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    drift.push_metrics(_summary(batch_name="T2_drift"), "http://pushgateway:9091")

    ((args, kwargs),) = calls
    assert args == ("pushgateway:9091",)
    assert kwargs["job"] == PUSHGATEWAY_JOB_NAME
    assert kwargs["grouping_key"] == {"batch": "T2_drift"}


def test_run_publishes_metrics_and_audit_row(tmp_path, monkeypatch) -> None:
    ref, cur = _write(tmp_path, "ref", _frame(seed=0)), _write(tmp_path, "cur", _drifted())
    html = tmp_path / "drift_T2.html"
    pushed, rows = [], []
    monkeypatch.setattr(drift, "push_metrics", lambda summary, url: pushed.append(summary))
    monkeypatch.setattr(drift, "insert_drift_run", lambda row, dsn: rows.append(row) or 1)

    summary = drift.run(ref, cur, "T2_drift", html_report_path=html)

    assert pushed == [summary]
    (row,) = rows
    assert set(row) == {
        "batch_name",
        "model_name",
        "model_version",
        "dataset_drift_detected",
        "drifted_features_share",
        "max_feature_psi",
        "prediction_drift_score",
        "enps_missing_ratio",
        "daily_hours_mean",
        "mean_predicted_prob",
        "report_path",
    }
    assert row["batch_name"] == "T2_drift"
    assert row["model_name"] == "corptech_employee_churn"
    assert row["model_version"] == "7"
    assert row["dataset_drift_detected"] is True
    assert row["report_path"] == str(html)
    assert row["enps_missing_ratio"] == pytest.approx(0.15, abs=1e-3)


def test_insert_sql_matches_drift_runs_table() -> None:
    ddl = (
        Path(__file__).resolve().parent.parent / "infra" / "postgres" / "init-databases.sql"
    ).read_text("utf-8")
    row = drift.drift_run_row(_summary(), "m", "1", None)
    for column in row:
        assert column in ddl
        assert f"%({column})s" in drift.INSERT_DRIFT_RUN_SQL
