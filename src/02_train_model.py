"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Pipeline:
1. Load the labelled entity spine `(emp_id, event_timestamp, churned_within_30d)` from T0.
2. Pull point-in-time-correct features from Feast (`get_historical_features`, in chunks).
3. Keep rows with a complete 30-day history and split strictly by time:
   train = before `cutoff - embargo`, validation = `cutoff` .. `val_end` (`src.common.model_eval`).
4. Train every candidate in `src.common.training.CANDIDATES` (Logistic Regression baseline,
   LightGBM challenger), each in its own MLflow run with params, metrics, a feature
   importance PNG and a pyfunc model with signature.
5. The candidate with the highest business profit is the challenger. The current
   `@champion` (if any) is re-scored on the same validation rows, and the challenger is
   registered and gets the alias only if `decide_promotion` says so.
"""

from __future__ import annotations

import argparse
import logging
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.common.config import Settings
from src.common.feast_utils import get_historical_features_chunked
from src.common.model_eval import PRIMARY_METRIC, decide_promotion, temporal_split
from src.common.training import (
    CANDIDATES,
    FEAST_FEATURES,
    TARGET_COLUMN,
    CandidateResult,
    evaluate,
    keep_full_history,
    pick_best,
    to_xy,
    train_and_log_candidate,
)

logger = logging.getLogger("train_model")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURE_VIEW_NAME = "employee_churn_features"
DEFAULT_EMBARGO_DAYS = 30
# Labels of the last days before the end of T0 (2026-06-30) are the least complete.
DEFAULT_VAL_END_DATE = "2026-06-19"
# Pinned to the versions in the image so MLflow does not spend time inferring them.
MODEL_REQUIREMENTS = [
    f"{pkg}=={version(pkg)}"
    for pkg in ("mlflow", "scikit-learn", "lightgbm", "pandas", "numpy", "cloudpickle")
]


def load_training_frame(entity_input: Path, feast_repo: Path) -> pd.DataFrame:
    """Labelled spine + point-in-time features from Feast, full 30-day windows only."""
    from feast import FeatureStore

    spine = pd.read_parquet(entity_input, columns=["emp_id", "event_timestamp", TARGET_COLUMN])
    spine["event_timestamp"] = pd.to_datetime(spine["event_timestamp"], utc=True)

    store = FeatureStore(repo_path=str(feast_repo))
    refs = [f"{FEATURE_VIEW_NAME}:{name}" for name in FEAST_FEATURES]
    frame = get_historical_features_chunked(store, spine, refs)

    full = keep_full_history(frame)
    logger.info(
        "Feast: %s rows retrieved, %s with a full 30-day history (dropped %s warm-up rows)",
        f"{len(frame):,}",
        f"{len(full):,}",
        f"{len(frame) - len(full):,}",
    )
    return full


def current_champion_metrics(
    model_name: str, champion_alias: str, val: pd.DataFrame
) -> dict[str, float] | None:
    """Metrics of the current champion on *this* validation set, or None if there is none.

    Re-scoring makes the comparison fair even if the champion was trained with another
    cutoff, and its threshold is re-chosen on these rows exactly like the challenger's.
    If the champion cannot be loaded or scored, its logged metrics are used instead.
    """
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    try:
        champion = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        logger.info("No '%s@%s' yet: only the absolute gates apply", model_name, champion_alias)
        return None

    uri = f"models:/{model_name}@{champion_alias}"
    try:
        X_val, y_val = to_xy(val)
        scored = mlflow.pyfunc.load_model(uri).predict(X_val)
        # Same treatment as the challenger: profit-optimal threshold on these rows.
        metrics = evaluate(y_val, scored["prediction_proba"].to_numpy())
        logger.info("Champion v%s re-scored on the validation set", champion.version)
        return metrics
    except Exception as exc:  # noqa: BLE001 - fall back to stored metrics, see docstring
        logger.warning("Could not re-score %s (%s); using its logged metrics", uri, exc)
        return dict(client.get_run(champion.run_id).data.metrics) if champion.run_id else {}


def promote_if_better(
    best: CandidateResult,
    champion_metrics: dict[str, float] | None,
    model_name: str,
    champion_alias: str,
) -> bool:
    import mlflow
    from mlflow import MlflowClient

    decision = decide_promotion(best.metrics, champion_metrics)
    client = MlflowClient()
    outcome = "promoted" if decision.promote else "rejected"
    client.set_tag(best.run_id, "promotion_decision", outcome)
    client.set_tag(best.run_id, "promotion_reason", decision.reason)
    logger.info("Promotion decision for %s: %s", best.name, decision.reason)
    if not decision.promote:
        return False

    registered = mlflow.register_model(best.model_uri, model_name)
    client.set_registered_model_alias(model_name, champion_alias, registered.version)
    for key, value in {"model_family": best.name, "promotion_reason": decision.reason}.items():
        client.set_model_version_tag(model_name, registered.version, key, value)
    logger.info("Registered %s v%s and set @%s", model_name, registered.version, champion_alias)
    return True


def train_and_register(
    frame: pd.DataFrame,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    val_end_date: str | None = DEFAULT_VAL_END_DATE,
    code_paths: list[str] | None = None,
) -> tuple[list[CandidateResult], CandidateResult, bool]:
    """Everything after feature retrieval. Separate from `run` so tests can skip Feast."""
    import mlflow

    split = temporal_split(frame, cutoff_date, embargo_days=embargo_days, val_end=val_end_date)
    split_params = {
        "cutoff_date": cutoff_date,
        "embargo_days": embargo_days,
        "val_end_date": val_end_date or "end of data",
    }
    logger.info(
        "Split: train %s rows (< %s minus %sd), validation %s rows (%s .. %s)",
        f"{len(split.train):,}",
        cutoff_date,
        embargo_days,
        f"{len(split.val):,}",
        cutoff_date,
        val_end_date or "end of data",
    )

    mlflow.set_experiment(experiment_name)
    results = [
        train_and_log_candidate(
            name,
            build(),
            split.train,
            split.val,
            split_params,
            pip_requirements=MODEL_REQUIREMENTS,
            code_paths=code_paths,
        )
        for name, build in CANDIDATES.items()
    ]
    for r in results:
        logger.info(
            "%-20s roc_auc=%.3f f1=%.3f %s=%s threshold=%.3f",
            r.name,
            r.metrics["roc_auc"],
            r.metrics["f1"],
            PRIMARY_METRIC,
            f"{r.metrics[PRIMARY_METRIC]:,.0f}",
            r.metrics["threshold"],
        )

    best = pick_best(results)
    champion_metrics = current_champion_metrics(model_name, champion_alias, split.val)
    promoted = promote_if_better(best, champion_metrics, model_name, champion_alias)
    return results, best, promoted


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    embargo_days: int = DEFAULT_EMBARGO_DAYS,
    val_end_date: str | None = DEFAULT_VAL_END_DATE,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    import mlflow

    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    frame = load_training_frame(entity_input, feast_repo)
    train_and_register(
        frame,
        experiment_name=experiment_name,
        model_name=model_name,
        champion_alias=champion_alias,
        cutoff_date=cutoff_date,
        embargo_days=embargo_days,
        val_end_date=val_end_date,
        # Ship the wrapper code with the model so it loads outside this repo, too.
        code_paths=[str(PROJECT_ROOT / "src")],
    )


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    parser.add_argument(
        "--embargo-days",
        type=int,
        default=DEFAULT_EMBARGO_DAYS,
        help="Days before the cutoff left out of training, = label horizon (default: 30).",
    )
    parser.add_argument(
        "--val-end-date",
        default=DEFAULT_VAL_END_DATE,
        help=f"Last validation day, inclusive (default: {DEFAULT_VAL_END_DATE}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("feast", "botocore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
        embargo_days=args.embargo_days,
        val_end_date=args.val_end_date,
    )
