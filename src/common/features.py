"""Shared PySpark feature engineering for training (Milestone 1) and inference (Milestone 3).

Keeping the rolling-window logic in one place guarantees that the features served by Feast
for training and the features recomputed on production batches are identical.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ENTITY_KEY = "emp_id"
TIMESTAMP_COL = "event_timestamp"
CREATED_TIMESTAMP_COL = "created_timestamp"
TARGET_COL = "churned_within_30d"

OVERTIME_HOURS_THRESHOLD = 9.0

ROLLING_FEATURES: list[str] = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

CATEGORICAL_FEATURES: list[str] = ["department", "seniority_level", "work_mode"]

NUMERIC_PROFILE_FEATURES: list[str] = [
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
]

# Every feature exposed through the Feast FeatureView (order is stable for model inputs).
FEATURE_COLUMNS: list[str] = CATEGORICAL_FEATURES + NUMERIC_PROFILE_FEATURES + ROLLING_FEATURES


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append leak-free 7-day / 30-day rolling behavioural features per employee.

    Windows are ordered by `event_timestamp` and only look backwards
    (`rowsBetween(-6, 0)` / `rowsBetween(-29, 0)`): each row aggregates the current
    daily snapshot and earlier ones, never future rows. Input rows are one daily snapshot
    per employee, so 7 / 30 rows correspond to 7 / 30 calendar days.
    """
    by_emp = Window.partitionBy(ENTITY_KEY).orderBy(TIMESTAMP_COL)
    w7 = by_emp.rowsBetween(-6, Window.currentRow)
    w30 = by_emp.rowsBetween(-29, Window.currentRow)

    is_overtime = F.when(F.col("daily_hours") > OVERTIME_HOURS_THRESHOLD, 1).otherwise(0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(w7).cast("long"))
        .withColumn(
            "weekend_work_days_30d",
            F.sum(F.coalesce(F.col("is_weekend_work"), F.lit(0))).over(w30).cast("long"),
        )
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
    )


def build_feature_table(df: DataFrame) -> DataFrame:
    """Select the Feast offline feature table: keys, timestamps and all served features."""
    with_rolling = add_rolling_features(df).withColumn(CREATED_TIMESTAMP_COL, F.current_timestamp())
    return with_rolling.select(ENTITY_KEY, TIMESTAMP_COL, CREATED_TIMESTAMP_COL, *FEATURE_COLUMNS)
