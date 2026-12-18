"""Unit tests for the shared PySpark rolling feature logic (Milestone 1 / 3)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")

from src.common.features import (  # noqa: E402
    FEATURE_COLUMNS,
    ROLLING_FEATURES,
    add_rolling_features,
    build_feature_table,
)


@pytest.fixture(scope="module")
def spark():
    from src.common.spark_session import get_spark_session

    session = get_spark_session("test-features", master="local[1]", shuffle_partitions=1)
    yield session
    session.stop()


def _daily_rows(emp_id: str, hours: list[float], weekend: list[int] | None = None) -> list[dict]:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    weekend = weekend or [0] * len(hours)
    return [
        {
            "emp_id": emp_id,
            "event_timestamp": start + timedelta(days=i),
            "daily_hours": h,
            "is_weekend_work": w,
            "billable_ratio": 0.5,
        }
        for i, (h, w) in enumerate(zip(hours, weekend, strict=True))
    ]


def _to_pandas(spark, rows: list[dict]) -> pd.DataFrame:
    out = add_rolling_features(spark.createDataFrame(pd.DataFrame(rows))).toPandas()
    return out.sort_values(["emp_id", "event_timestamp"]).reset_index(drop=True)


def test_rolling_windows_cover_7_and_30_rows(spark) -> None:
    hours = [float(i) for i in range(1, 41)]  # 40 days: 1, 2, ..., 40
    out = _to_pandas(spark, _daily_rows("EMP_A", hours))

    last = out.iloc[-1]
    assert last["avg_daily_hours_7d"] == pytest.approx(sum(hours[-7:]) / 7)
    assert last["avg_daily_hours_30d"] == pytest.approx(sum(hours[-30:]) / 30)
    # First row only sees itself.
    assert out.iloc[0]["avg_daily_hours_7d"] == pytest.approx(1.0)


def test_overtime_and_weekend_counts(spark) -> None:
    hours = [8.0, 9.0, 9.5, 10.0, 7.0, 11.0, 6.0, 12.0]
    weekend = [0, 0, 1, 0, 0, 1, 0, 0]
    out = _to_pandas(spark, _daily_rows("EMP_B", hours, weekend))

    # Last 7 rows: 9.0, 9.5, 10.0, 7.0, 11.0, 6.0, 12.0 -> strictly > 9.0: 9.5, 10, 11, 12
    assert out.iloc[-1]["overtime_days_7d"] == 4
    assert out.iloc[-1]["weekend_work_days_30d"] == 2


def test_no_future_leakage(spark) -> None:
    base = [8.0] * 20
    spiked = base[:10] + [14.0] * 10  # only the future changes
    out_base = _to_pandas(spark, _daily_rows("EMP_C", base))
    out_spiked = _to_pandas(spark, _daily_rows("EMP_C", spiked))

    pd.testing.assert_frame_equal(
        out_base.loc[:9, ROLLING_FEATURES], out_spiked.loc[:9, ROLLING_FEATURES]
    )
    assert out_spiked.loc[10, "avg_daily_hours_7d"] > out_base.loc[10, "avg_daily_hours_7d"]


def test_employees_are_isolated(spark) -> None:
    rows = _daily_rows("EMP_D", [8.0] * 5) + _daily_rows("EMP_E", [12.0] * 5)
    out = _to_pandas(spark, rows)
    assert set(out.loc[out["emp_id"] == "EMP_D", "avg_daily_hours_7d"]) == {8.0}
    assert set(out.loc[out["emp_id"] == "EMP_E", "overtime_days_7d"]) == {1, 2, 3, 4, 5}


def test_feature_table_schema(spark) -> None:
    rows = _daily_rows("EMP_F", [8.0] * 3)
    pdf = pd.DataFrame(rows)
    for col in FEATURE_COLUMNS:
        if col not in pdf:
            pdf[col] = "x" if col in {"department", "seniority_level", "work_mode"} else 1.0
    table = build_feature_table(spark.createDataFrame(pdf))
    assert table.columns == ["emp_id", "event_timestamp", "created_timestamp", *FEATURE_COLUMNS]
