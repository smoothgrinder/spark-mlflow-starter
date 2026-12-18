"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

Objects registered by `feast -c feature_repo apply`:
- `employee` Entity keyed by `emp_id`.
- `employee_churn_features_source` FileSource: the Parquet table that
  `src/01_build_features.py` writes to MinIO.
- `employee_churn_features` FeatureView: engineered features (rolling, trend,
  department) plus profile and survey attributes, served offline (MinIO) and
  online (Redis).
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
# Features are daily. A short TTL makes a request without a recent row return NULLs instead
# of silently reusing weeks-old values (e.g. asking for July when the table ends in June).
DEFAULT_FEATURE_TTL = timedelta(days=7)
FEATURE_VIEW_NAME = "employee_churn_features"

employee = Entity(
    name="employee",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee (EMP_0001 ... EMP_1200).",
)

employee_churn_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)

# Same names and order as ENGINEERED_FEATURE_COLUMNS in src/common/features.py.
ENGINEERED_FEATURES: list[Field] = [
    Field(name="avg_daily_hours_7d", dtype=Float64),
    Field(name="avg_daily_hours_30d", dtype=Float64),
    Field(name="overtime_days_7d", dtype=Int64),
    Field(name="weekend_work_days_30d", dtype=Int64),
    Field(name="avg_billable_ratio_30d", dtype=Float64),
    Field(name="hours_trend_7d_vs_30d", dtype=Float64),
    Field(name="enps_change_30d", dtype=Float64),
    Field(name="enps_vs_dept", dtype=Float64),
    Field(name="hours_vs_dept_30d", dtype=Float64),
]

# Days of history inside the 30-day window; used to filter rows, not as a model input.
HISTORY_FIELD = Field(name="history_days_30d", dtype=Int64)

PROFILE_AND_SURVEY_FEATURES: list[Field] = [
    Field(name="department", dtype=String),
    Field(name="seniority_level", dtype=String),
    Field(name="work_mode", dtype=String),
    Field(name="compa_ratio", dtype=Float64),
    Field(name="tenure_years", dtype=Float64),
    Field(name="months_since_promotion", dtype=Float64),
    Field(name="distance_km", dtype=Float64),
    Field(name="daily_hours", dtype=Float64),
    Field(name="enps_score", dtype=Float64),
    Field(name="work_life_balance", dtype=Float64),
    Field(name="compensation_fairness", dtype=Float64),
    Field(name="manager_support", dtype=Float64),
    Field(name="career_growth", dtype=Float64),
]

employee_churn_features = FeatureView(
    name=FEATURE_VIEW_NAME,
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    schema=[*ENGINEERED_FEATURES, HISTORY_FIELD, *PROFILE_AND_SURVEY_FEATURES],
    source=employee_churn_source,
    online=True,
    tags={"team": "people_analytics", "milestone": "1"},
)
