"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

Pipeline:
1. Read the production batch (`--input`) with PySpark and prepend up to 29 days of raw
   history (`--history`, default the T0 snapshot table) so the 7d / 30d rolling windows on
   the first days of the batch are as complete as they were during training.
2. Recompute the rolling features with the same shared code used by Milestone 1
   (`src.common.features.add_rolling_features`), then drop the history rows again.
3. Load the model purely by Registry URI (`--model-uri`, default
   `models:/corptech_employee_churn@champion`) and align the batch to the model's own
   input signature (column order + dtypes). Nothing is imported from `02_train_model.py`:
   model family, hyperparameters and the profit-tuned threshold all live inside the
   registered pyfunc, which returns `prediction` (0/1) and `prediction_proba`.
4. Write entity keys, every raw monitored input column, the rolling features, the
   predictions and lineage metadata (`batch_name`, `model_uri`, `model_version`,
   `scored_at`) to `--output` Parquet for Milestone 4 drift monitoring.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.common.config import Settings
from src.common.features import ENTITY_KEY, ROLLING_FEATURES, TARGET_COL, TIMESTAMP_COL

# The widest rolling window is 30 daily snapshots: the current row plus 29 earlier days.
HISTORY_LOOKBACK_DAYS = 29

PREDICTION_COLUMNS = ["prediction", "prediction_proba"]
METADATA_COLUMNS = ["batch_name", "model_uri", "model_version", "scored_at"]


# --------------------------------------------------------------------------------------
# Features (PySpark)
# --------------------------------------------------------------------------------------
def select_history(history, batch_start: datetime, lookback_days: int = HISTORY_LOOKBACK_DAYS):
    """Rows of `history` from the `lookback_days` calendar days just before `batch_start`.

    Filtering by calendar days (not row counts) means a batch that does not directly follow
    the history (e.g. the August T2 batch vs. the January-June T0 table) gets no stale
    warm-up rows mixed into its windows.
    """
    from pyspark.sql import functions as F

    window_start = batch_start - timedelta(days=lookback_days)
    ts = F.col(TIMESTAMP_COL)
    return history.where((ts >= F.lit(window_start)) & (ts < F.lit(batch_start)))


def build_batch_features(batch, history=None):
    """Batch rows enriched with rolling features, using `history` only as window warm-up."""
    from pyspark.sql import functions as F

    from src.common.features import add_rolling_features

    is_batch = "_is_batch_row"
    combined = batch.withColumn(is_batch, F.lit(True))
    if history is not None:
        warmup = history.drop(TARGET_COL).withColumn(is_batch, F.lit(False))
        combined = combined.unionByName(warmup, allowMissingColumns=True)
    scored = add_rolling_features(combined).where(F.col(is_batch)).drop(is_batch)
    return scored.select(*batch.columns, *ROLLING_FEATURES)


def compute_batch_features(input_path: Path, history_path: Path | None) -> pd.DataFrame:
    """Read the batch (+ optional history) with PySpark and return UTC-aware pandas."""
    from pyspark.sql import functions as F

    from src.common.spark_session import get_spark_session

    spark = get_spark_session(
        "corptech-churn-batch-inference",
        extra_conf={"spark.sql.execution.arrow.pyspark.enabled": "true"},
    )
    try:
        batch = spark.read.parquet(str(input_path))
        history = None
        if history_path is not None and history_path.exists():
            batch_start = batch.agg(F.min(TIMESTAMP_COL)).first()[0]
            history = select_history(spark.read.parquet(str(history_path)), batch_start)
            print(
                f"History warm-up: {history.count():,} rows from {history_path} in the "
                f"{HISTORY_LOOKBACK_DAYS} days before {batch_start:%Y-%m-%d}"
            )
        elif history_path is not None:
            print(f"History file {history_path} not found: rolling windows start cold.")
        features = build_batch_features(batch, history).orderBy(ENTITY_KEY, TIMESTAMP_COL)
        pdf = features.toPandas()
    finally:
        spark.stop()

    # Spark returns naive timestamps in the session time zone (UTC): make them explicit UTC.
    pdf[TIMESTAMP_COL] = pd.to_datetime(pdf[TIMESTAMP_COL])
    if pdf[TIMESTAMP_COL].dt.tz is None:
        pdf[TIMESTAMP_COL] = pdf[TIMESTAMP_COL].dt.tz_localize("UTC")
    else:
        pdf[TIMESTAMP_COL] = pdf[TIMESTAMP_COL].dt.tz_convert("UTC")
    return pdf


# --------------------------------------------------------------------------------------
# Model (MLflow Registry)
# --------------------------------------------------------------------------------------
def align_to_signature(df: pd.DataFrame, input_schema) -> pd.DataFrame:
    """Select and cast the model inputs exactly as the registered signature declares them.

    Numeric columns become float64 so NULLs (e.g. T2's missing `enps_score`) arrive as NaN
    and are handled by the model's own imputer; string columns become object with None.
    """
    names = input_schema.input_names()
    missing = [name for name in names if name not in df.columns]
    if missing:
        raise ValueError(f"Batch is missing model input columns: {missing}")

    X = pd.DataFrame(index=df.index)
    for spec in input_schema.inputs:
        col = df[spec.name]
        type_name = getattr(spec.type, "name", str(spec.type))
        if type_name == "string":
            X[spec.name] = col.astype("object").where(col.notna(), None)
        elif type_name in {"double", "float"}:
            X[spec.name] = pd.to_numeric(col, errors="coerce").astype("float64")
        elif type_name in {"long", "integer"}:
            X[spec.name] = pd.to_numeric(col, errors="coerce").astype("int64")
        else:
            X[spec.name] = col
    return X


def resolve_model_version(model_uri: str) -> str:
    """Registry version behind a `models:/name@alias` or `models:/name/version` URI."""
    if not model_uri.startswith("models:/"):
        return "unknown"
    ref = model_uri.removeprefix("models:/")
    if "@" in ref:
        from mlflow import MlflowClient

        name, alias = ref.split("@", 1)
        return str(MlflowClient().get_model_version_by_alias(name, alias).version)
    _, _, version = ref.partition("/")
    return version or "unknown"


def score(features: pd.DataFrame, model) -> pd.DataFrame:
    """Run the pyfunc on signature-aligned inputs and validate its outputs."""
    X = align_to_signature(features, model.metadata.get_input_schema())
    preds = pd.DataFrame(model.predict(X), index=features.index)
    missing = [c for c in PREDICTION_COLUMNS if c not in preds.columns]
    if missing:
        raise ValueError(f"Model output is missing columns {missing}: got {list(preds.columns)}")

    preds = preds[PREDICTION_COLUMNS]
    if preds.isna().any().any():
        raise ValueError("Model returned NaN predictions")
    if not preds["prediction_proba"].between(0.0, 1.0).all():
        raise ValueError("prediction_proba outside [0, 1]")
    preds["prediction"] = preds["prediction"].astype("int64")
    preds["prediction_proba"] = preds["prediction_proba"].astype("float64")
    return preds


def assemble_output(
    features: pd.DataFrame,
    preds: pd.DataFrame,
    batch_name: str,
    model_uri: str,
    model_version: str,
    scored_at: datetime | None = None,
) -> pd.DataFrame:
    """Keys + raw monitored inputs + rolling features + predictions + lineage metadata."""
    out = pd.concat([features, preds], axis=1)
    out["batch_name"] = batch_name
    out["model_uri"] = model_uri
    out["model_version"] = model_version
    out["scored_at"] = pd.Timestamp(scored_at or datetime.now(timezone.utc))
    return out.reset_index(drop=True)


def summarize(out: pd.DataFrame) -> str:
    flagged = int(out["prediction"].sum())
    proba = out["prediction_proba"]
    nulls = out.drop(columns=PREDICTION_COLUMNS + METADATA_COLUMNS).isna().sum()
    nulls = {k: int(v) for k, v in nulls.items() if v}
    return (
        f"{len(out):,} rows, {out[ENTITY_KEY].nunique():,} employees, "
        f"{out[TIMESTAMP_COL].min():%Y-%m-%d} .. {out[TIMESTAMP_COL].max():%Y-%m-%d}\n"
        f"  flagged for retention: {flagged:,} rows ({flagged / len(out):.2%}), "
        f"{out.loc[out['prediction'] == 1, ENTITY_KEY].nunique():,} employees\n"
        f"  prediction_proba: mean {proba.mean():.4f}, median {proba.median():.4f}, "
        f"max {proba.max():.4f}\n"
        f"  input NULLs: {nulls or 'none'}"
    )


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
    history_path: Path | None = Path("data/raw_T0_train.parquet"),
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    import mlflow

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    features = compute_batch_features(input_path, history_path)
    print(f"Computed rolling features for {len(features):,} rows of {input_path}")

    model = mlflow.pyfunc.load_model(model_uri)
    model_version = resolve_model_version(model_uri)
    print(f"Loaded {model_uri} (version {model_version})")

    preds = score(features, model)
    out = assemble_output(features, preds, batch_name, model_uri, model_version)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(output_path, index=False)
    print(f"[{batch_name}] wrote {output_path}: {summarize(out)}")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    parser.add_argument(
        "--history",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Raw snapshots preceding the batch, used only to warm up rolling windows "
        "(default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Compute rolling windows from the batch alone (cold start).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
        history_path=None if args.no_history else args.history,
    )
