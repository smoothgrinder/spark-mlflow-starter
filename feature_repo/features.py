"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

- `employee`: the `emp_id` entity.
- `employee_features_source`: the offline feature table written by `src/01_build_features.py`
  to MinIO (`s3_endpoint_override` points Feast's S3 client at MinIO).
- `employee_churn_features`: rolling behavioural features plus profile & survey attributes,
  served offline (point-in-time joins) and online (Redis).

Apply with `feast -c feature_repo apply` (or `FeatureStore.apply(...)`).
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

employee = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee identifier (EMP_0001 .. EMP_1200).",
)

employee_features_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)

employee_churn_features = FeatureView(
    name="employee_churn_features",
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    online=True,
    source=employee_features_source,
    schema=[
        # Profile (categorical)
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        # Profile (numeric)
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),
        Field(name="daily_hours", dtype=Float64),
        # Pulse survey drivers
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
        # Leak-free rolling behavioural features
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int64),
        Field(name="weekend_work_days_30d", dtype=Int64),
        Field(name="avg_billable_ratio_30d", dtype=Float64),
    ],
    tags={"team": "people-analytics", "use_case": "30d_employee_churn"},
)
