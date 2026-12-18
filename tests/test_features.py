"""Milestone 1 tests: leak-free engineered features and Feast definitions."""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

pyspark = pytest.importorskip("pyspark")
pytest.importorskip("feast")

from pyspark.sql import DataFrame, SparkSession  # noqa: E402

from feature_repo.features import (  # noqa: E402
    DEFAULT_FEATURE_TTL,
    ENGINEERED_FEATURES,
    FEATURE_VIEW_NAME,
    employee,
    employee_churn_features,
)
from src.common.features import (  # noqa: E402
    DEPARTMENT_FEATURE_COLUMNS,
    ENGINEERED_FEATURE_COLUMNS,
    HISTORY_DAYS_COLUMN,
    ROLLING_FEATURE_COLUMNS,
    TREND_FEATURE_COLUMNS,
    add_engineered_features,
    add_rolling_features,
)

START = datetime(2026, 1, 1, tzinfo=timezone.utc)

# One list entry per calendar day starting at START; `None` means "no row that day".
Hours = list[float | None]


@pytest.fixture(scope="module")
def spark() -> Iterator[SparkSession]:
    session = (
        SparkSession.builder.master("local[1]")
        .appName("test_features")
        # The tests convert collected (naive) timestamps back assuming UTC.
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _panel(spark: SparkSession, hours_by_emp: dict[str, Hours]) -> DataFrame:
    rows = []
    for emp_id, hours in hours_by_emp.items():
        for day, h in enumerate(hours):
            if h is None:
                continue
            ts = START + timedelta(days=day)
            rows.append((emp_id, ts, float(h), int(ts.weekday() >= 5 and h > 0), 0.5))
    return spark.createDataFrame(
        rows,
        "emp_id string, event_timestamp timestamp, daily_hours double, "
        "is_weekend_work int, billable_ratio double",
    )


def _collect(df: DataFrame) -> dict[tuple[str, int], dict]:
    out = {}
    for r in df.collect():
        day = (r["event_timestamp"].replace(tzinfo=timezone.utc) - START).days
        out[(r["emp_id"], day)] = r.asDict()
    return out


def _features(spark: SparkSession, hours_by_emp: dict[str, Hours]) -> dict[tuple[str, int], dict]:
    return _collect(add_rolling_features(_panel(spark, hours_by_emp)))


# --- window arithmetic ------------------------------------------------------------------


def test_rolling_values_match_hand_computation(spark: SparkSession) -> None:
    hours: Hours = [8.0, 10.0, 0.0, 12.0, 8.0, 8.0, 8.0, 10.0]
    rows = _features(spark, {"EMP_A": hours})

    day7 = rows[("EMP_A", 7)]  # 7-day window = days 1..7
    assert day7["avg_daily_hours_7d"] == pytest.approx(sum(hours[1:8]) / 7)
    assert day7["overtime_days_7d"] == 3  # 10, 12, 10 are > 9h
    assert day7["avg_daily_hours_30d"] == pytest.approx(sum(hours) / 8)  # only 8 days exist

    day0 = rows[("EMP_A", 0)]  # first day: window holds only itself
    assert day0["avg_daily_hours_7d"] == pytest.approx(8.0)
    assert day0["overtime_days_7d"] == 0


def test_window_covers_calendar_days_not_rows(spark: SparkSession) -> None:
    # Day 4 is missing. On day 9 the 7-day window is days 3..9, so it must NOT include
    # day 2 (which a 7-*row* window would pull in to make up for the gap).
    hours: Hours = [1.0, 1.0, 50.0, 2.0, None, 2.0, 2.0, 2.0, 2.0, 2.0]
    day9 = _features(spark, {"EMP_A": hours})[("EMP_A", 9)]
    assert day9["avg_daily_hours_7d"] == pytest.approx(2.0)


def test_history_days_counts_rows_inside_the_30_day_window(spark: SparkSession) -> None:
    rows = _features(spark, {"EMP_A": [8.0] * 40})
    assert rows[("EMP_A", 0)][HISTORY_DAYS_COLUMN] == 1
    assert rows[("EMP_A", 28)][HISTORY_DAYS_COLUMN] == 29
    assert rows[("EMP_A", 29)][HISTORY_DAYS_COLUMN] == 30
    assert rows[("EMP_A", 39)][HISTORY_DAYS_COLUMN] == 30


# --- leakage ---------------------------------------------------------------------------


def test_changing_the_future_never_changes_the_past(spark: SparkSession) -> None:
    base: Hours = [8.0] * 40
    future_spike: Hours = base[:35] + [20.0] * 5
    before = _features(spark, {"EMP_A": base})
    after = _features(spark, {"EMP_A": future_spike})

    changed = [
        (day, col)
        for day in range(35)
        for col in ROLLING_FEATURE_COLUMNS
        if before[("EMP_A", day)][col] != after[("EMP_A", day)][col]
    ]
    assert changed == []
    assert after[("EMP_A", 35)]["avg_daily_hours_7d"] > before[("EMP_A", 35)]["avg_daily_hours_7d"]


def test_windows_do_not_cross_employees(spark: SparkSession) -> None:
    rows = _features(spark, {"EMP_A": [2.0] * 10, "EMP_B": [12.0] * 10})
    assert rows[("EMP_A", 9)]["avg_daily_hours_7d"] == pytest.approx(2.0)
    assert rows[("EMP_B", 9)]["overtime_days_7d"] == 7


# --- trend and department features ----------------------------------------------------


def _staff_panel(spark: SparkSession, rows: list[tuple[str, str, int, float, float]]) -> DataFrame:
    """Rows of (emp_id, department, day, daily_hours, enps_score)."""
    data = [
        (emp, dept, START + timedelta(days=day), hours, 0, 0.5, enps)
        for emp, dept, day, hours, enps in rows
    ]
    return spark.createDataFrame(
        data,
        "emp_id string, department string, event_timestamp timestamp, daily_hours double, "
        "is_weekend_work int, billable_ratio double, enps_score double",
    )


def test_hours_trend_is_short_minus_long_average(spark: SparkSession) -> None:
    rows = [("EMP_A", "Data", d, 8.0 if d < 20 else 11.0, 5.0) for d in range(30)]
    out = _collect(add_engineered_features(_staff_panel(spark, rows)))[("EMP_A", 29)]
    assert out["hours_trend_7d_vs_30d"] == pytest.approx(
        out["avg_daily_hours_7d"] - out["avg_daily_hours_30d"]
    )
    assert out["hours_trend_7d_vs_30d"] > 0


def test_enps_change_compares_with_first_day_of_the_30_day_window(spark: SparkSession) -> None:
    rows = [("EMP_A", "Data", d, 8.0, 5.0 if d < 20 else 8.0) for d in range(40)]
    out = _collect(add_engineered_features(_staff_panel(spark, rows)))
    assert out[("EMP_A", 15)]["enps_change_30d"] == pytest.approx(0.0)
    assert out[("EMP_A", 39)]["enps_change_30d"] == pytest.approx(3.0)  # day 10 -> day 39


def test_department_features_compare_with_same_day_colleagues(spark: SparkSession) -> None:
    rows = [
        ("EMP_A", "Data", 0, 6.0, 4.0),
        ("EMP_B", "Data", 0, 10.0, 8.0),
        ("EMP_C", "Sales", 0, 1.0, 0.0),
    ]
    out = _collect(add_engineered_features(_staff_panel(spark, rows)))
    assert out[("EMP_A", 0)]["enps_vs_dept"] == pytest.approx(-2.0)
    assert out[("EMP_B", 0)]["enps_vs_dept"] == pytest.approx(2.0)
    assert out[("EMP_A", 0)]["hours_vs_dept_30d"] == pytest.approx(-2.0)
    assert out[("EMP_C", 0)]["enps_vs_dept"] == pytest.approx(0.0)


def test_colleagues_future_does_not_change_department_features(spark: SparkSession) -> None:
    base = [("EMP_A", "Data", d, 8.0, 5.0) for d in range(10)]
    calm = base + [("EMP_B", "Data", d, 8.0, 5.0) for d in range(10)]
    spike = base + [
        ("EMP_B", "Data", d, 8.0 if d < 7 else 14.0, 5.0 if d < 7 else 0.0) for d in range(10)
    ]
    before = _collect(add_engineered_features(_staff_panel(spark, calm)))
    after = _collect(add_engineered_features(_staff_panel(spark, spike)))
    for day in range(7):
        for col in DEPARTMENT_FEATURE_COLUMNS:
            assert before[("EMP_A", day)][col] == after[("EMP_A", day)][col], (day, col)


def test_engineered_columns_cover_every_group() -> None:
    assert ENGINEERED_FEATURE_COLUMNS == (
        *ROLLING_FEATURE_COLUMNS,
        *TREND_FEATURE_COLUMNS,
        *DEPARTMENT_FEATURE_COLUMNS,
    )


# --- feature table --------------------------------------------------------------------


def test_feature_table_is_deterministic_and_has_no_target(spark: SparkSession) -> None:
    build = importlib.import_module("src.01_build_features").build_feature_table
    raw = _panel(spark, {"EMP_A": [8.0] * 3}).selectExpr(
        "*",
        "'Data' as department",
        "'Mid' as seniority_level",
        "'Hybrid' as work_mode",
        *[
            f"1.0 as {c}"
            for c in (
                "compa_ratio",
                "tenure_years",
                "months_since_promotion",
                "distance_km",
                "enps_score",
                "work_life_balance",
                "compensation_fairness",
                "manager_support",
                "career_growth",
            )
        ],
        "0 as churned_within_30d",
    )
    created_at = datetime(2026, 7, 1, tzinfo=timezone.utc)

    table = build(raw, created_at=created_at)
    rows = table.collect()

    assert "churned_within_30d" not in table.columns
    # Spark returns naive datetimes in the Python process's local time zone.
    assert {r["created_timestamp"].astimezone(timezone.utc) for r in rows} == {created_at}


# --- Feast definitions ----------------------------------------------------------------


def test_feast_definitions_expose_features_but_not_target() -> None:
    assert employee.join_key == "emp_id"
    assert employee_churn_features.name == FEATURE_VIEW_NAME
    assert employee_churn_features.online is True
    names = {f.name for f in employee_churn_features.features}
    assert set(ROLLING_FEATURE_COLUMNS) <= names
    assert "churned_within_30d" not in names
    source = employee_churn_features.batch_source
    assert source.timestamp_field == "event_timestamp"
    assert source.created_timestamp_column == "created_timestamp"


def test_feast_engineered_fields_match_spark_columns() -> None:
    assert [f.name for f in ENGINEERED_FEATURES] == list(ENGINEERED_FEATURE_COLUMNS)


def test_ttl_is_short_so_stale_features_surface_as_nulls() -> None:
    assert timedelta(days=1) <= DEFAULT_FEATURE_TTL <= timedelta(days=7)
    assert employee_churn_features.ttl == DEFAULT_FEATURE_TTL


# --- online store refresh -------------------------------------------------------------


class _RecordingStore:
    """Records the order of calls `sync_feast` makes on a Feast store."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.config = object()
        store = self

        class _Online:
            def delete_table(self, config: object, table: object) -> None:
                store.calls.append(f"delete_table:{table.name}")

        class _Provider:
            online_store = _Online()

        self._provider = _Provider()

    def _get_provider(self) -> object:
        return self._provider

    def apply(self, objects: list) -> None:
        self.calls.append("apply")

    def materialize(self, **kwargs: object) -> None:
        self.calls.append("materialize")


def test_sync_feast_clears_online_rows_before_materializing() -> None:
    # Redis skips rows whose timestamp is not newer than the stored one, so a full rebuild
    # with the same last day would leave old or missing values without this step.
    sync_feast = importlib.import_module("src.01_build_features").sync_feast
    store = _RecordingStore()
    day = datetime(2026, 6, 30, tzinfo=timezone.utc)

    sync_feast(store, start=pd.Timestamp(day), end=pd.Timestamp(day))

    assert store.calls == ["apply", f"delete_table:{FEATURE_VIEW_NAME}", "materialize"]
