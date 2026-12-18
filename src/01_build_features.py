"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read the daily employee panel (`data/raw_T0_train.parquet`) with PySpark.
2. Add leak-free rolling, trend and department features (`src.common.features`).
3. Write the feature table (without the target!) to MinIO as Parquet.
4. `feast apply` the definitions from `feature_repo/features.py`, materialize the
   latest values per employee into Redis, and verify point-in-time retrieval.

Re-running is idempotent: the offline table is overwritten with identical content
(`created_timestamp` is derived from the data, not from the wall clock).
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from feature_repo.features import (
    DEFAULT_FEATURE_TTL,
    FEATURE_VIEW_NAME,
    OFFLINE_FEATURES_URI,
    PROFILE_AND_SURVEY_FEATURES,
    employee,
    employee_churn_features,
)
from src.common.feast_utils import ENTITY_KEYS, get_historical_features_chunked
from src.common.features import (
    ENGINEERED_FEATURE_COLUMNS,
    HISTORY_DAYS_COLUMN,
    add_engineered_features,
)
from src.common.spark_session import get_spark_session

if TYPE_CHECKING:
    from feast import FeatureStore

logger = logging.getLogger("build_features")

FEATURE_COLUMNS: list[str] = [
    *ENGINEERED_FEATURE_COLUMNS,
    HISTORY_DAYS_COLUMN,
    *(f.name for f in PROFILE_AND_SURVEY_FEATURES),
]
OUTPUT_COLUMNS: list[str] = [*ENTITY_KEYS, "created_timestamp", *FEATURE_COLUMNS]
VERIFY_SAMPLE_SIZE = 2_000
PIT_TOLERANCE = 1e-9


class FeatureVerificationError(RuntimeError):
    """A post-build check on the offline/online feature store failed."""


@dataclass(frozen=True)
class OfflineWriteResult:
    rows: int
    start: pd.Timestamp
    end: pd.Timestamp
    entity_spine: pd.DataFrame  # (emp_id, event_timestamp) of every written row


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise FeatureVerificationError(message)


def _from_epoch(seconds: int) -> pd.Timestamp:
    # Spark returns naive datetimes in the *Python process* timezone; epoch seconds are
    # timezone-free, so the result is correct on any host.
    return pd.Timestamp(seconds, unit="s", tz="UTC")


def _refs(columns: list[str] | tuple[str, ...]) -> list[str]:
    return [f"{FEATURE_VIEW_NAME}:{name}" for name in columns]


def to_s3a(uri: str) -> str:
    """Spark's Hadoop connector understands `s3a://`; Feast/pyarrow use `s3://`."""
    return "s3a://" + uri.removeprefix("s3://") if uri.startswith("s3://") else uri


def build_feature_table(raw: DataFrame, created_at: datetime) -> DataFrame:
    """Engineered features + profile/survey attributes keyed by (emp_id, event_timestamp).

    The label column is deliberately not selected: the feature store also serves inference,
    where no label exists.
    """
    return (
        add_engineered_features(raw)
        .withColumn("created_timestamp", F.lit(created_at).cast("timestamp"))
        .select(*OUTPUT_COLUMNS)
    )


def write_offline_features(input_path: Path, output_uri: str) -> OfflineWriteResult:
    """Compute features with Spark and overwrite the offline Parquet table in MinIO."""
    spark = get_spark_session(
        "01_build_features",
        # INT64 micros (UTC) instead of legacy INT96, so pyarrow/Feast read back
        # `timestamp[us, tz=UTC]`.
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        raw = spark.read.parquet(str(input_path))
        stats = raw.agg(
            F.count("*").alias("rows"),
            F.countDistinct(*ENTITY_KEYS).alias("keys"),
            F.min(F.col("event_timestamp").cast("long")).alias("start"),
            F.max(F.col("event_timestamp").cast("long")).alias("end"),
        ).first()
        if stats["rows"] != stats["keys"]:
            raise FeatureVerificationError(
                f"{stats['rows'] - stats['keys']} duplicate (emp_id, event_timestamp) rows "
                f"in {input_path}"
            )
        end = _from_epoch(stats["end"])

        # One output file is fine for ~200k rows; drop coalesce(1) for larger tables.
        build_feature_table(raw, created_at=end.to_pydatetime()).coalesce(1).write.mode(
            "overwrite"
        ).parquet(to_s3a(output_uri))
        spine = raw.select(*ENTITY_KEYS).toPandas()
    finally:
        spark.stop()

    spine["event_timestamp"] = pd.to_datetime(spine["event_timestamp"], utc=True)
    logger.info("Wrote %s feature rows to %s", f"{stats['rows']:,}", output_uri)
    return OfflineWriteResult(
        rows=int(stats["rows"]), start=_from_epoch(stats["start"]), end=end, entity_spine=spine
    )


def sync_feast(store: FeatureStore, start: pd.Timestamp, end: pd.Timestamp) -> None:
    """Register definitions and load the latest row per employee in [start, end] into Redis."""
    store.apply([employee, employee_churn_features])
    logger.info("Feast apply: entity '%s', feature view '%s'", employee.name, FEATURE_VIEW_NAME)
    # The Redis store skips a row whose timestamp is not newer than the stored one. Every run
    # rebuilds the whole table with the same last day, so clear the view first; otherwise new
    # or recalculated features would never reach Redis.
    store._get_provider().online_store.delete_table(store.config, employee_churn_features)
    store.materialize(
        start_date=start.to_pydatetime(),
        end_date=(end + timedelta(seconds=1)).to_pydatetime(),
        feature_views=[FEATURE_VIEW_NAME],
    )


def verify_point_in_time(store: FeatureStore, spine: pd.DataFrame) -> None:
    """Prove that historical retrieval is complete, leak-free and TTL-bounded, and Redis works."""
    keys = list(ENTITY_KEYS)
    checked = [*ENGINEERED_FEATURE_COLUMNS, HISTORY_DAYS_COLUMN]

    # 1) Full spine at exact timestamps: one row back per row requested, no NULL features.
    hist = get_historical_features_chunked(store, spine, _refs(FEATURE_COLUMNS))
    nulls = int(hist[checked].isna().sum().sum())
    _require(nulls == 0, f"{nulls} NULL engineered feature values in historical retrieval")
    logger.info(
        "[PIT] %s rows requested -> %s returned, 0 NULLs", f"{len(spine):,}", f"{len(hist):,}"
    )

    # 2) Asking at 23:59 must resolve to that same day's row, never to the next day's.
    sample = spine.sample(n=min(VERIFY_SAMPLE_SIZE, len(spine)), random_state=42)
    probe = sample.assign(
        event_timestamp=sample["event_timestamp"] + timedelta(hours=23, minutes=59)
    )
    late = get_historical_features_chunked(store, probe, _refs(["avg_daily_hours_7d"]))
    expected = hist.set_index(keys)["avg_daily_hours_7d"].reindex(
        pd.MultiIndex.from_frame(sample[keys])
    )
    diff = np.abs(late["avg_daily_hours_7d"].to_numpy() - expected.to_numpy())
    mismatches = int((~(diff <= PIT_TOLERANCE)).sum())  # NaN counts as a mismatch
    _require(mismatches == 0, f"{mismatches} rows resolved to a different day (leakage?)")
    logger.info("[PIT] +23:59 probe: every row resolved to its own day")

    # 3) Past the TTL there must be no value at all (no silent reuse of stale rows).
    last_day = spine["event_timestamp"].max()
    stale = pd.DataFrame(
        {
            "emp_id": spine.loc[spine["event_timestamp"] == last_day, "emp_id"].head(50).to_numpy(),
            "event_timestamp": last_day + DEFAULT_FEATURE_TTL + timedelta(days=1),
        }
    )
    stale_hist = get_historical_features_chunked(store, stale, _refs(["avg_daily_hours_7d"]))
    _require(
        bool(stale_hist["avg_daily_hours_7d"].isna().all()),
        "features older than the TTL were returned",
    )
    logger.info("[TTL] requests %s after the last row return NULL", DEFAULT_FEATURE_TTL)

    # 4) Redis holds the latest offline row for an employee active on the last day.
    # Feast does not apply the TTL to online reads, so the June snapshot is still served
    # months later; online freshness has to be monitored separately.
    emp_id = str(stale["emp_id"].iloc[0])
    started = time.perf_counter()
    online = store.get_online_features(
        features=_refs(ENGINEERED_FEATURE_COLUMNS), entity_rows=[{"emp_id": emp_id}]
    ).to_dict()
    latency_ms = (time.perf_counter() - started) * 1000
    offline_last = hist.set_index(keys).loc[(emp_id, last_day)]
    for col in ENGINEERED_FEATURE_COLUMNS:
        value = online[col][0]
        _require(value is not None, f"online store returned NULL for {emp_id}.{col}")
        _require(
            abs(float(value) - float(offline_last[col])) <= PIT_TOLERANCE,
            f"online {emp_id}.{col}={value} != offline {offline_last[col]}",
        )
    logger.info(
        "[Online] %s matches its %s offline row (lookup %.0f ms)",
        emp_id,
        last_day.date(),
        latency_ms,
    )


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    written = write_offline_features(input_path, output_uri)
    if skip_materialize:
        return

    from feast import FeatureStore

    store = FeatureStore(repo_path=str(feast_repo))
    sync_feast(store, written.start, written.end)
    verify_point_in_time(store, written.entity_spine)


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
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("feast", "botocore"):  # "Registry cache expired" on every Feast call
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
