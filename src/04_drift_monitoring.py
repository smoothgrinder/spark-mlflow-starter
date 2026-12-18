"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Pipeline:
1. Load the reference frame (`--reference`) and the scored production batch (`--current`,
   written by `03_batch_inference.py`). The reference is ideally the T0 training table scored
   by the same @champion (`data/predictions_T0_reference.parquet`, produced by `make infer`),
   so `prediction_proba` has a baseline. A raw T0 file also works: prediction drift is then
   skipped and reported as `0.0`.
2. Monitor the 16 raw input columns (+ `prediction_proba` when both frames have it) with one
   Evidently 0.7 report: `DataDriftPreset(method="psi")`, a `ValueDrift` PSI on
   `prediction_proba` and a `MissingValueCount` on `enps_score`. Save it as HTML.
3. Reduce `snapshot.dict()` to a `DriftSummary` and decide whether the batch is drifted
   (see `decide_drift` for the rule and why calendar features are not allowed to trigger it).
4. Push gauges to the Pushgateway (job `corptech_churn_drift`, grouping key `batch`) using the
   metric names Grafana and its alert rules expect, and insert one audit row into Postgres
   `mlops_monitoring.drift_runs`.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

# The 16 raw input columns shared by T0 / T1 / T2 (everything except keys and the label).
CATEGORICAL_COLUMNS: list[str] = ["department", "seniority_level", "work_mode", "is_weekend_work"]
NUMERIC_COLUMNS: list[str] = [
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
MONITORED_COLUMNS: list[str] = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS
PREDICTION_COL = "prediction_proba"

# Evidently marks a single column drifted at PSI >= 0.1 (its default for method="psi").
COLUMN_PSI_THRESHOLD = 0.1
# Batch-level decision rule (see `decide_drift`).
DRIFT_SHARE_THRESHOLD = 0.3
PREDICTION_PSI_THRESHOLD = 0.2
SEVERE_FEATURE_PSI = 0.25
# Features that grow with the calendar by construction: any batch scored after the reference
# window shifts them (T1 already shows PSI ~0.2-0.7). They are monitored and pushed, but a
# shift in them alone is expected ageing, not an incident, so it may not fire the alert.
CALENDAR_FEATURES: frozenset[str] = frozenset({"tenure_years", "months_since_promotion"})


@dataclass
class DriftSummary:
    """Everything Grafana and the `drift_runs` audit table need for one batch."""

    batch_name: str
    monitored_columns: list[str]
    drifted_columns: list[str]
    drifted_features_share: float
    feature_psi: dict[str, float]
    prediction_drift_score: float
    missing_ratios: dict[str, float]
    daily_hours_mean: float
    mean_predicted_prob: float
    dataset_drift_detected: bool = False
    drift_reasons: list[str] = field(default_factory=list)

    @property
    def max_feature_psi(self) -> float:
        return max(self.feature_psi.values(), default=0.0)

    @property
    def enps_missing_ratio(self) -> float:
        return self.missing_ratios.get("enps_score", 0.0)


# --------------------------------------------------------------------------------------
# Evidently
# --------------------------------------------------------------------------------------
def monitored_columns(ref: pd.DataFrame, cur: pd.DataFrame) -> list[str]:
    """Raw input columns present in both frames, plus `prediction_proba` if both have it."""
    missing = [c for c in MONITORED_COLUMNS if c not in cur.columns]
    if missing:
        raise ValueError(f"Current batch is missing monitored columns: {missing}")
    missing = [c for c in MONITORED_COLUMNS if c not in ref.columns]
    if missing:
        raise ValueError(f"Reference is missing monitored columns: {missing}")
    cols = list(MONITORED_COLUMNS)
    if PREDICTION_COL in ref.columns and PREDICTION_COL in cur.columns:
        cols.append(PREDICTION_COL)
    return cols


def build_report(columns: list[str]):
    from evidently import Report
    from evidently.metrics import MissingValueCount, ValueDrift
    from evidently.presets import DataDriftPreset

    metrics = [DataDriftPreset(columns=columns, method="psi", drift_share=DRIFT_SHARE_THRESHOLD)]
    if PREDICTION_COL in columns:
        metrics.append(
            ValueDrift(column=PREDICTION_COL, method="psi", threshold=PREDICTION_PSI_THRESHOLD)
        )
    metrics.append(MissingValueCount(column="enps_score"))
    return Report(metrics, include_tests=True)


def to_dataset(df: pd.DataFrame, columns: list[str]):
    """Evidently Dataset with explicit column types (0/1 flags are categories, not numbers)."""
    from evidently import DataDefinition, Dataset

    definition = DataDefinition(
        numerical_columns=[c for c in columns if c not in CATEGORICAL_COLUMNS],
        categorical_columns=[c for c in columns if c in CATEGORICAL_COLUMNS],
    )
    return Dataset.from_pandas(df[columns].reset_index(drop=True), data_definition=definition)


def run_report(ref: pd.DataFrame, cur: pd.DataFrame, columns: list[str]):
    report = build_report(columns)
    return report.run(
        reference_data=to_dataset(ref, columns), current_data=to_dataset(cur, columns)
    )


def _metric_type(metric: dict) -> str:
    return metric.get("config", {}).get("type", "").rsplit(":", 1)[-1]


def column_psi(result: dict) -> dict[str, float]:
    """PSI per column from every `ValueDrift` metric in an Evidently 0.7 `snapshot.dict()`."""
    psi: dict[str, float] = {}
    for metric in result["metrics"]:
        if _metric_type(metric) == "ValueDrift":
            value = float(metric["value"])
            psi[metric["config"]["column"]] = 0.0 if math.isnan(value) else value
    return psi


def summarize_result(
    result: dict, cur: pd.DataFrame, batch_name: str, columns: list[str]
) -> DriftSummary:
    psi = column_psi(result)
    drifted = [c for c in columns if psi.get(c, 0.0) >= COLUMN_PSI_THRESHOLD]
    share = next(
        (
            float(m["value"]["share"])
            for m in result["metrics"]
            if _metric_type(m) == "DriftedColumnsCount"
        ),
        len(drifted) / len(columns),
    )
    has_proba = PREDICTION_COL in cur.columns
    summary = DriftSummary(
        batch_name=batch_name,
        monitored_columns=columns,
        drifted_columns=drifted,
        drifted_features_share=share,
        feature_psi={c: psi.get(c, 0.0) for c in columns if c != PREDICTION_COL},
        prediction_drift_score=psi.get(PREDICTION_COL, 0.0),
        missing_ratios={c: float(cur[c].isna().mean()) for c in MONITORED_COLUMNS},
        daily_hours_mean=float(cur["daily_hours"].mean()),
        mean_predicted_prob=float(cur[PREDICTION_COL].mean()) if has_proba else 0.0,
    )
    summary.dataset_drift_detected, summary.drift_reasons = decide_drift(summary)
    return summary


def decide_drift(summary: DriftSummary) -> tuple[bool, list[str]]:
    """Batch-level drift flag pushed as `mlops_dataset_drift_detected` (1.0 = alert).

    Fires when any of these holds:
    - dataset drift: at least 30% of monitored columns drifted (PSI >= 0.1 each);
    - prediction drift: PSI on `prediction_proba` >= 0.2;
    - severe feature drift: a non-calendar input has PSI >= 0.25, the usual "significant
      shift" PSI cut-off. Without this, one input moving by a huge amount (T2's
      `daily_hours`, PSI ~4.4) is diluted to 3/17 drifted columns and never alerts.
    """
    reasons = []
    if summary.drifted_features_share >= DRIFT_SHARE_THRESHOLD:
        reasons.append(
            f"drifted share {summary.drifted_features_share:.3f} >= {DRIFT_SHARE_THRESHOLD}"
        )
    if summary.prediction_drift_score >= PREDICTION_PSI_THRESHOLD:
        reasons.append(
            f"prediction PSI {summary.prediction_drift_score:.3f} >= {PREDICTION_PSI_THRESHOLD}"
        )
    for col, value in sorted(summary.feature_psi.items(), key=lambda kv: -kv[1]):
        if col not in CALENDAR_FEATURES and value >= SEVERE_FEATURE_PSI:
            reasons.append(f"{col} PSI {value:.3f} >= {SEVERE_FEATURE_PSI}")
    return bool(reasons), reasons


# --------------------------------------------------------------------------------------
# Sinks: Prometheus Pushgateway + Postgres
# --------------------------------------------------------------------------------------
def build_registry(summary: DriftSummary):
    """Prometheus registry with every gauge Grafana's dashboard and alert rules query."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()

    def gauge(name: str, doc: str, labels: tuple[str, ...] = ()) -> Gauge:
        return Gauge(name, doc, labelnames=labels, registry=registry)

    gauge(METRIC_DATASET_DRIFT_DETECTED, "1 when the batch is flagged as drifted").set(
        float(summary.dataset_drift_detected)
    )
    gauge(METRIC_DATASET_DRIFT_SHARE, "Share of monitored columns with PSI drift").set(
        summary.drifted_features_share
    )
    gauge(METRIC_PREDICTION_DRIFT_SCORE, "PSI on prediction_proba").set(
        summary.prediction_drift_score
    )
    gauge(METRIC_MEAN_PREDICTED_PROB, "Mean predicted churn probability").set(
        summary.mean_predicted_prob
    )
    psi = gauge(METRIC_DATA_DRIFT_PSI, "Per-feature PSI vs the reference", ("feature",))
    for col, value in summary.feature_psi.items():
        psi.labels(feature=col).set(value)
    missing = gauge(METRIC_MISSING_VALUE_RATIO, "Missing-value share per feature", ("feature",))
    for col, value in summary.missing_ratios.items():
        missing.labels(feature=col).set(value)
    return registry


def push_metrics(summary: DriftSummary, gateway_url: str) -> None:
    """PUT the batch's metric group, replacing any earlier push for the same batch."""
    from prometheus_client import push_to_gateway

    push_to_gateway(
        gateway_url.removeprefix("http://"),
        job=PUSHGATEWAY_JOB_NAME,
        registry=build_registry(summary),
        grouping_key={"batch": summary.batch_name},
    )


INSERT_DRIFT_RUN_SQL = """
INSERT INTO drift_runs (
    batch_name, model_name, model_version, dataset_drift_detected, drifted_features_share,
    max_feature_psi, prediction_drift_score, enps_missing_ratio, daily_hours_mean,
    mean_predicted_prob, report_path
) VALUES (
    %(batch_name)s, %(model_name)s, %(model_version)s, %(dataset_drift_detected)s,
    %(drifted_features_share)s, %(max_feature_psi)s, %(prediction_drift_score)s,
    %(enps_missing_ratio)s, %(daily_hours_mean)s, %(mean_predicted_prob)s, %(report_path)s
) RETURNING id
"""


def drift_run_row(
    summary: DriftSummary, model_name: str, model_version: str, report_path: Path | None
) -> dict:
    return {
        "batch_name": summary.batch_name,
        "model_name": model_name,
        "model_version": model_version,
        "dataset_drift_detected": summary.dataset_drift_detected,
        "drifted_features_share": summary.drifted_features_share,
        "max_feature_psi": summary.max_feature_psi,
        "prediction_drift_score": summary.prediction_drift_score,
        "enps_missing_ratio": summary.enps_missing_ratio,
        "daily_hours_mean": summary.daily_hours_mean,
        "mean_predicted_prob": summary.mean_predicted_prob,
        "report_path": str(report_path) if report_path else None,
    }


def insert_drift_run(row: dict, dsn: str) -> int:
    import psycopg2

    conn = psycopg2.connect(dsn)
    try:
        with conn, conn.cursor() as cur:
            cur.execute(INSERT_DRIFT_RUN_SQL, row)
            return int(cur.fetchone()[0])
    finally:
        conn.close()


def model_lineage(cur: pd.DataFrame, default_name: str) -> tuple[str, str]:
    """Registered model name and version recorded by `03_batch_inference.py`."""
    version = str(cur["model_version"].iloc[0]) if "model_version" in cur.columns else "unknown"
    name = default_name
    if "model_uri" in cur.columns:
        uri = str(cur["model_uri"].iloc[0])
        if uri.startswith("models:/"):
            name = uri.removeprefix("models:/").split("@", 1)[0].split("/", 1)[0]
    return name, version


def format_summary(summary: DriftSummary) -> str:
    top = sorted(summary.feature_psi.items(), key=lambda kv: -kv[1])[:5]
    status = "DRIFT" if summary.dataset_drift_detected else "STABLE"
    return (
        f"[{summary.batch_name}] {status}"
        f"{' (' + '; '.join(summary.drift_reasons) + ')' if summary.drift_reasons else ''}\n"
        f"  drifted columns: {len(summary.drifted_columns)}/{len(summary.monitored_columns)} "
        f"(share {summary.drifted_features_share:.3f}) {summary.drifted_columns}\n"
        f"  top feature PSI: {', '.join(f'{c}={v:.4f}' for c, v in top)}\n"
        f"  prediction PSI: {summary.prediction_drift_score:.4f}, "
        f"mean predicted prob: {summary.mean_predicted_prob:.4f}\n"
        f"  enps_score missing: {summary.enps_missing_ratio:.2%}, "
        f"daily_hours mean: {summary.daily_hours_mean:.3f}"
    )


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
    publish: bool = True,
) -> DriftSummary:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    settings = Settings.from_env()
    ref = pd.read_parquet(reference_path)
    cur = pd.read_parquet(current_path)
    columns = monitored_columns(ref, cur)
    if PREDICTION_COL not in columns:
        print(
            f"{reference_path} has no {PREDICTION_COL}: prediction drift is not measured "
            "(score the reference with 03_batch_inference.py to enable it)."
        )

    snapshot = run_report(ref, cur, columns)
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))

    summary = summarize_result(snapshot.dict(), cur, batch_name, columns)
    print(format_summary(summary))
    if html_report_path is not None:
        print(f"  HTML report: {html_report_path}")

    if publish:
        push_metrics(summary, settings.pushgateway_url)
        model_name, model_version = model_lineage(cur, settings.mlflow_model_name)
        row = drift_run_row(summary, model_name, model_version, html_report_path)
        run_id = insert_drift_run(row, settings.monitoring_postgres_dsn)
        print(
            f"  pushed to {settings.pushgateway_url} (job={PUSHGATEWAY_JOB_NAME}, "
            f"batch={batch_name}); drift_runs id={run_id} ({model_name} v{model_version})"
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference Parquet: the scored T0 (data/predictions_T0_reference.parquet) or "
        "raw T0 (data/raw_T0_train.parquet, no prediction drift).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    parser.add_argument(
        "--no-publish",
        action="store_true",
        help="Only print the summary and write the HTML report: skip Pushgateway and Postgres.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
        publish=not args.no_publish,
    )
