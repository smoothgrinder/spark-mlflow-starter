"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Pipeline:
1. Load the labelled entity spine `(emp_id, event_timestamp, churned_within_30d)` from
   `--entity-input` (`data/raw_T0_train.parquet`).
2. Pull point-in-time-correct training features via `FeatureStore.get_historical_features(...)`
   (chunked by time, see `src.common.feast_utils`).
3. Split strictly by time at `--cutoff-date` (train < cutoff <= validation). The last
   `--tuning-days` of the training period are held out to pick the decision threshold that
   maximises Business Profit, so validation metrics stay out-of-time.
4. Train every model family (Logistic Regression baseline, LightGBM challenger) inside a
   scikit-learn `Pipeline` with median imputation and `class_weight="balanced"`.
5. Log params, feature list, `roc_auc` / `f1` / `business_profit_eur`, a feature-importance PNG
   and a pyfunc model with an `infer_signature(...)` input/output schema to MLflow.
6. Champion gate: re-score the current `models:/<model_name>@<champion_alias>` on the same
   validation window; register the best candidate and move `@champion` to it only if it earns
   strictly more Business Profit (EUR) (exact tie: higher ROC-AUC). A rejected challenger's run
   stays logged in MLflow, but `@champion` does not move.
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.common.config import Settings
from src.common.features import FEATURE_COLUMNS, TARGET_COL
from src.common.training import (
    DEFAULT_PARAMS,
    INTERVENTION_COST_EUR,
    MODEL_FAMILIES,
    RETENTION_SAVINGS_EUR,
    best_profit_threshold,
    build_pipeline,
    evaluate,
    feature_importance,
    load_training_frame,
    plot_feature_importance,
    prepare_features,
    split_summary,
    temporal_split,
    threshold_tuning_split,
)

PRIMARY_METRIC = "business_profit_eur"
LOGGED_METRICS = ("roc_auc", "f1", "business_profit_eur", "precision", "recall")


@dataclass
class Candidate:
    family: str
    run_id: str
    model_uri: str
    threshold: float
    metrics: dict[str, float]


def train_candidate(
    family: str,
    split,
    tuning_days: int,
    cutoff_date: str,
    session_id: str,
) -> Candidate:
    """Fit one model family, tune its threshold, evaluate on validation and log to MLflow."""
    import mlflow
    from mlflow.models import infer_signature

    from src.common.churn_model import ChurnClassifier

    params = DEFAULT_PARAMS[family]
    tuning = threshold_tuning_split(split.train, tuning_days)

    with mlflow.start_run(run_name=family) as run:
        mlflow.set_tags(
            {
                "model_family": family,
                "training_session": session_id,
                "stage": "02_train_model",
            }
        )

        # 1) Threshold: fit on train minus the tuning window, maximise profit on that window.
        tuner = build_pipeline(family).fit(prepare_features(tuning.train), tuning.train[TARGET_COL])
        tune_proba = tuner.predict_proba(prepare_features(tuning.valid))[:, 1]
        threshold = best_profit_threshold(tuning.valid[TARGET_COL], tune_proba)

        # 2) Final model: refit on the full training period, evaluate out-of-time.
        X_train, y_train = prepare_features(split.train), split.train[TARGET_COL]
        X_valid, y_valid = prepare_features(split.valid), split.valid[TARGET_COL]
        pipeline = build_pipeline(family).fit(X_train, y_train)
        proba = pipeline.predict_proba(X_valid)[:, 1]
        metrics = evaluate(y_valid, proba, threshold)

        mlflow.log_params({f"model__{k}": v for k, v in params.items()})
        mlflow.log_params(
            {
                "model_family": family,
                "cutoff_date": cutoff_date,
                "threshold_tuning_days": tuning_days,
                "threshold_tuning_start": tuning.valid["event_timestamp"].min().date(),
                "decision_threshold": round(threshold, 6),
                "n_features": len(FEATURE_COLUMNS),
                "features": ",".join(FEATURE_COLUMNS),
                "retention_savings_eur": RETENTION_SAVINGS_EUR,
                "intervention_cost_eur": INTERVENTION_COST_EUR,
            }
        )
        mlflow.log_dict({"features": FEATURE_COLUMNS}, "feature_list.json")
        mlflow.log_metrics({k: v for k, v in split_summary(split).items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        importance = feature_importance(pipeline)
        fig = plot_feature_importance(importance, f"{family} feature importance")
        mlflow.log_figure(fig, "feature_importance.png")
        mlflow.log_dict(importance.round(6).to_dict(), "feature_importance.json")

        model = ChurnClassifier(pipeline, threshold, FEATURE_COLUMNS)
        example = X_valid.head(5)
        signature = infer_signature(example, model.predict(None, example))
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=signature,
            input_example=example,
            code_paths=["src"],
        )

    print(
        f"[{family}] threshold={threshold:.4f}  roc_auc={metrics['roc_auc']:.4f}  "
        f"f1={metrics['f1']:.4f}  profit=EUR {metrics['business_profit_eur']:,.0f}  "
        f"(TP={metrics['tp']}, FP={metrics['fp']})  run={run.info.run_id}"
    )
    return Candidate(family, run.info.run_id, info.model_uri, threshold, metrics)


def should_promote(challenger: dict, champion: dict | None) -> tuple[bool, str]:
    """Champion gate rule: higher Business Profit wins; on an exact tie, higher ROC-AUC wins.

    An equal challenger never replaces the champion, so re-running training on the same data
    keeps `@champion` where it is.
    """
    if champion is None:
        return True, "no existing champion"
    c_profit, k_profit = challenger[PRIMARY_METRIC], champion[PRIMARY_METRIC]
    reason = f"challenger EUR {c_profit:,.0f} vs champion EUR {k_profit:,.0f}"
    if c_profit != k_profit:
        return c_profit > k_profit, reason
    c_auc, k_auc = challenger["roc_auc"], champion["roc_auc"]
    reason += f" (tie; ROC-AUC {c_auc:.4f} vs {k_auc:.4f})"
    return c_auc > k_auc, reason


def score_champion(model_name: str, alias: str, split) -> tuple[str | None, dict | None]:
    """Re-evaluate the current @champion on this validation window (None if no champion)."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    try:
        version = MlflowClient().get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None, None

    champion = mlflow.pyfunc.load_model(f"models:/{model_name}@{alias}")
    output = champion.predict(prepare_features(split.valid))
    # The champion applies its own registered decision threshold inside `predict`.
    metrics = evaluate(
        split.valid[TARGET_COL], output["prediction_proba"], pred=output["prediction"]
    )
    return version.version, metrics


def champion_gate(candidate: Candidate, model_name: str, alias: str, split) -> bool:
    """Register `candidate` and move `@alias` to it only if it beats the current champion."""
    import mlflow
    from mlflow import MlflowClient

    client = MlflowClient()
    champ_version, champ_metrics = score_champion(model_name, alias, split)
    challenger_profit = candidate.metrics[PRIMARY_METRIC]
    promote, reason = should_promote(candidate.metrics, champ_metrics)
    if champ_version is not None:
        reason = reason.replace("champion", f"champion v{champ_version}", 1)

    with mlflow.start_run(run_id=candidate.run_id):
        mlflow.set_tag("champion_gate", "promoted" if promote else "rejected")
        mlflow.set_tag("champion_gate_reason", reason)
        if champ_metrics is not None:
            mlflow.log_metric("champion_business_profit_eur", champ_metrics[PRIMARY_METRIC])
            mlflow.log_metric("champion_roc_auc", champ_metrics["roc_auc"])

    if not promote:
        print(f"Champion gate: KEEP @{alias} (v{champ_version}); {reason}.")
        return False

    version = mlflow.register_model(candidate.model_uri, model_name)
    client.set_registered_model_alias(model_name, alias, version.version)
    for key, value in {
        "model_family": candidate.family,
        "decision_threshold": f"{candidate.threshold:.6f}",
        "business_profit_eur": f"{challenger_profit:.0f}",
        "roc_auc": f"{candidate.metrics['roc_auc']:.4f}",
        "source_run_id": candidate.run_id,
    }.items():
        client.set_model_version_tag(model_name, version.version, key, value)
    print(f"Champion gate: PROMOTED {model_name} v{version.version} to @{alias}; {reason}.")
    return True


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    model_families: tuple[str, ...] = MODEL_FAMILIES,
    tuning_days: int = 28,
) -> bool:
    """Train model using Feast historical features and promote @champion in MLflow."""
    import mlflow
    from feast import FeatureStore

    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)

    store = FeatureStore(repo_path=str(feast_repo))
    frame = load_training_frame(store, entity_input)
    split = temporal_split(frame, cutoff_date)
    summary = split_summary(split)
    print(
        "Temporal split @ {cut}: train {tr:,} rows / {tp:,} positives ({trr:.2%}, {te} employees)"
        " | valid {va:,} rows / {vp:,} positives ({var:.2%}, {ve} employees)".format(
            cut=cutoff_date,
            tr=summary["train_rows"],
            tp=summary["train_positives"],
            trr=summary["train_positive_rate"],
            te=summary["train_churned_employees"],
            va=summary["valid_rows"],
            vp=summary["valid_positives"],
            var=summary["valid_positive_rate"],
            ve=summary["valid_churned_employees"],
        )
    )

    session_id = uuid.uuid4().hex[:8]
    candidates = [
        train_candidate(family, split, tuning_days, cutoff_date, session_id)
        for family in model_families
    ]
    best = max(candidates, key=lambda c: (c.metrics[PRIMARY_METRIC], c.metrics["roc_auc"]))
    print(
        "Candidates: "
        + json.dumps({c.family: round(c.metrics[PRIMARY_METRIC]) for c in candidates})
        + f" -> challenger = {best.family}"
    )
    return champion_gate(best, model_name, champion_alias, split)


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
        "--model-families",
        nargs="+",
        choices=MODEL_FAMILIES,
        default=list(MODEL_FAMILIES),
        help="Model families to train (default: logistic_regression lightgbm).",
    )
    parser.add_argument(
        "--tuning-days",
        type=int,
        default=28,
        help="Days at the end of the train period used to tune the threshold (default: 28).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    pd.set_option("display.width", 120)
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
        model_families=tuple(args.model_families),
        tuning_days=args.tuning_days,
    )
