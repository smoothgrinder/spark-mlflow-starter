"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read the raw T0 snapshot table with PySpark.
2. Compute leak-free rolling 7d / 30d behavioural features per `emp_id`
   (`src.common.features.add_rolling_features`, backward-only `rowsBetween` windows).
3. Write the offline feature table as a single Parquet object to MinIO
   (`s3://feast-offline/features/employee_churn_features.parquet`, UTC timestamps).
4. `FeatureStore.apply(...)` the Entity / FileSource / FeatureView, materialize into Redis,
   and verify point-in-time-correct historical retrieval plus online lookups.
"""

from __future__ import annotations

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from feature_repo.features import OFFLINE_FEATURES_URI
from src.common.config import Settings
from src.common.features import (
    ENTITY_KEY,
    FEATURE_COLUMNS,
    ROLLING_FEATURES,
    TIMESTAMP_COL,
    build_feature_table,
)

FEATURE_VIEW_NAME = "employee_churn_features"
ONLINE_CHECK_EMP_ID = "EMP_0001"


def _s3_filesystem(settings: Settings):
    import s3fs

    return s3fs.S3FileSystem(
        key=settings.aws_access_key_id,
        secret=settings.aws_secret_access_key,
        client_kwargs={"endpoint_url": settings.s3_endpoint_url},
    )


def compute_features(input_path: Path) -> pd.DataFrame:
    """Compute the offline feature table in PySpark and return it as UTC-aware pandas."""
    from src.common.spark_session import get_spark_session

    spark = get_spark_session(
        "corptech-churn-build-features",
        extra_conf={"spark.sql.execution.arrow.pyspark.enabled": "true"},
    )
    try:
        raw = spark.read.parquet(str(input_path))
        features = build_feature_table(raw).orderBy(ENTITY_KEY, TIMESTAMP_COL)
        pdf = features.toPandas()
    finally:
        spark.stop()

    # Spark returns naive timestamps in the session time zone (UTC): make them explicit UTC.
    for col in (TIMESTAMP_COL, "created_timestamp"):
        pdf[col] = pd.to_datetime(pdf[col])
        if pdf[col].dt.tz is None:
            pdf[col] = pdf[col].dt.tz_localize("UTC")
        else:
            pdf[col] = pdf[col].dt.tz_convert("UTC")
    return pdf


def write_offline_features(pdf: pd.DataFrame, output_uri: str, settings: Settings) -> None:
    """Write the feature table as one Parquet object so Feast's FileSource can read it."""
    fs = _s3_filesystem(settings)
    table = pa.Table.from_pandas(pdf, preserve_index=False)
    with fs.open(output_uri.removeprefix("s3://"), "wb") as handle:
        pq.write_table(table, handle)
    print(f"Wrote {len(pdf):,} feature rows x {table.num_columns} columns to {output_uri}")


def apply_and_materialize(feast_repo: Path, pdf: pd.DataFrame):
    """Register Feast objects and load the latest feature values into Redis."""
    from feast import FeatureStore

    from feature_repo.features import employee, employee_churn_features, employee_features_source

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_features_source, employee_churn_features])
    print("Feast apply: entity 'emp_id', FileSource and FeatureView registered.")

    start = pdf[TIMESTAMP_COL].min().to_pydatetime()
    end = (pdf[TIMESTAMP_COL].max() + timedelta(seconds=1)).to_pydatetime()
    store.materialize(start_date=start, end_date=end)
    print(f"Materialized {FEATURE_VIEW_NAME} into Redis for {start:%Y-%m-%d} .. {end:%Y-%m-%d}")
    return store


def verify_feature_store(store, pdf: pd.DataFrame, sample_size: int = 2000) -> None:
    """Demonstrate point-in-time correctness (no future leakage) and online retrieval."""
    feature_refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEATURE_COLUMNS]
    sample = pdf[[ENTITY_KEY, TIMESTAMP_COL, *ROLLING_FEATURES]].sample(
        n=min(sample_size, len(pdf)), random_state=42
    )

    # 1) Exact-timestamp lookup: row count preserved, rolling features populated and equal to
    #    the values computed for that same snapshot.
    hist = store.get_historical_features(
        entity_df=sample[[ENTITY_KEY, TIMESTAMP_COL]], features=feature_refs
    ).to_df()
    assert len(hist) == len(sample), f"row count changed: {len(sample)} -> {len(hist)}"
    nulls = int(hist[ROLLING_FEATURES].isna().sum().sum())
    assert nulls == 0, f"{nulls} null rolling feature values in historical retrieval"
    merged = sample.merge(hist, on=[ENTITY_KEY, TIMESTAMP_COL], suffixes=("_expected", ""))
    exact = (
        (merged["avg_daily_hours_7d"] - merged["avg_daily_hours_7d_expected"]).abs() < 1e-9
    ).mean()
    print(
        f"Historical PIT join: {len(hist):,}/{len(sample):,} rows, 0 null rolling features, "
        f"{exact:.1%} exact match with the snapshot computed at that timestamp"
    )

    # 2) Leakage probe: ask for features one second *before* each snapshot. Feast must return
    #    the previous day's row (or nothing for an employee's first day), never the future one.
    ordered = pdf[[ENTITY_KEY, TIMESTAMP_COL, "avg_daily_hours_7d"]].sort_values(
        [ENTITY_KEY, TIMESTAMP_COL]
    )
    ordered["prev_avg_daily_hours_7d"] = ordered.groupby(ENTITY_KEY)["avg_daily_hours_7d"].shift(1)
    probe = sample[[ENTITY_KEY, TIMESTAMP_COL]].merge(ordered, on=[ENTITY_KEY, TIMESTAMP_COL])
    probe_entities = probe[[ENTITY_KEY, TIMESTAMP_COL]].copy()
    probe_entities[TIMESTAMP_COL] = probe_entities[TIMESTAMP_COL] - timedelta(seconds=1)
    early = store.get_historical_features(
        entity_df=probe_entities, features=[f"{FEATURE_VIEW_NAME}:avg_daily_hours_7d"]
    ).to_df()
    early[TIMESTAMP_COL] = early[TIMESTAMP_COL] + timedelta(seconds=1)
    check = probe.merge(early, on=[ENTITY_KEY, TIMESTAMP_COL], suffixes=("_current", ""))
    leaked = int(
        (check["avg_daily_hours_7d"].notna() & check["prev_avg_daily_hours_7d"].isna()).sum()
        + ((check["avg_daily_hours_7d"] - check["prev_avg_daily_hours_7d"]).abs() > 1e-9).sum()
    )
    assert leaked == 0, f"{leaked} rows returned values from the future"
    print(
        f"Leakage probe (t - 1s): {len(check):,} rows all resolved to the previous snapshot; "
        "0 future values"
    )

    # 3) Online store (Redis) lookup for an active employee.
    online = store.get_online_features(
        features=feature_refs, entity_rows=[{ENTITY_KEY: ONLINE_CHECK_EMP_ID}]
    ).to_dict()
    missing = [name for name in FEATURE_COLUMNS if online[name][0] is None]
    assert not missing, f"Online features missing for {ONLINE_CHECK_EMP_ID}: {missing}"
    preview = {name: online[name][0] for name in ROLLING_FEATURES}
    print(f"Online (Redis) features for {ONLINE_CHECK_EMP_ID}: {preview}")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    settings = Settings.from_env()
    pdf = compute_features(input_path)
    write_offline_features(pdf, output_uri, settings)
    if skip_materialize:
        return
    store = apply_and_materialize(feast_repo, pdf)
    verify_feature_store(store, pdf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
