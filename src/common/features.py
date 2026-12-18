"""Engineered features shared by training (M1/M2) and batch inference (M3).

Training and inference both call `add_engineered_features`, so the model always sees
features computed by the same code.

Three groups:
- rolling: 7-day / 30-day averages and counts of the employee's own activity;
- trend: how the last week or the last month differs from the longer baseline;
- department: the employee compared with colleagues from the same department on the
  same day (people tend to leave when they are worse off than their peers).

Windows are defined in calendar days (`rangeBetween` over epoch seconds) and end at the
current row, so a later day can never leak into a feature, and a missing day shrinks
the window instead of stretching it further back. Department features only look at the
same day, so they use the same information as the employee's own same-day values.
"""

from __future__ import annotations

from pyspark.sql import Column, DataFrame, Window
from pyspark.sql import functions as F

OVERTIME_HOURS_THRESHOLD = 9.0
SECONDS_PER_DAY = 86_400
FULL_WINDOW_DAYS = 30

ROLLING_FEATURE_COLUMNS: tuple[str, ...] = (
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
)
TREND_FEATURE_COLUMNS: tuple[str, ...] = (
    "hours_trend_7d_vs_30d",
    "enps_change_30d",
)
DEPARTMENT_FEATURE_COLUMNS: tuple[str, ...] = (
    "enps_vs_dept",
    "hours_vs_dept_30d",
)
ENGINEERED_FEATURE_COLUMNS: tuple[str, ...] = (
    *ROLLING_FEATURE_COLUMNS,
    *TREND_FEATURE_COLUMNS,
    *DEPARTMENT_FEATURE_COLUMNS,
)
# Number of daily rows inside the 30-day window (1..30). Not a model input: used to keep
# only rows whose 30-day features are computed over a complete window.
HISTORY_DAYS_COLUMN = "history_days_30d"


def _trailing_days(days: int) -> Window:
    """Window over the current day and the `days - 1` calendar days before it."""
    return (
        Window.partitionBy("emp_id")
        .orderBy(F.col("event_timestamp").cast("long"))
        .rangeBetween(-(days - 1) * SECONDS_PER_DAY, 0)
    )


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append the 7-day / 30-day rolling features and the 30-day history counter."""
    w7 = _trailing_days(7)
    w30 = _trailing_days(FULL_WINDOW_DAYS)
    is_overtime: Column = (F.col("daily_hours") > OVERTIME_HOURS_THRESHOLD).cast("long")

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(w7))
        .withColumn("weekend_work_days_30d", F.sum(F.col("is_weekend_work").cast("long")).over(w30))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
        .withColumn(HISTORY_DAYS_COLUMN, F.count(F.lit(1)).over(w30))
    )


def add_engineered_features(df: DataFrame) -> DataFrame:
    """Append rolling, trend and department features (see the module docstring)."""
    w30 = _trailing_days(FULL_WINDOW_DAYS)
    same_day_department = Window.partitionBy("department", "event_timestamp")

    rolled = add_rolling_features(df)
    return (
        rolled.withColumn(
            "hours_trend_7d_vs_30d", F.col("avg_daily_hours_7d") - F.col("avg_daily_hours_30d")
        )
        # Survey answers change slowly, so compare with the oldest answer in the window.
        .withColumn(
            "enps_change_30d",
            F.col("enps_score") - F.first("enps_score", ignorenulls=True).over(w30),
        )
        .withColumn(
            "enps_vs_dept",
            F.col("enps_score") - F.avg("enps_score").over(same_day_department),
        )
        .withColumn(
            "hours_vs_dept_30d",
            F.col("avg_daily_hours_30d") - F.avg("avg_daily_hours_30d").over(same_day_department),
        )
    )
