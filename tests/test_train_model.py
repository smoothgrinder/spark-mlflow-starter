"""Tests for the Milestone 2 @champion gate (`src/02_train_model.py`)."""

from __future__ import annotations

import importlib
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("sklearn")

from src.common.features import FEATURE_COLUMNS, TARGET_COL  # noqa: E402
from src.common.training import (  # noqa: E402
    NUMERIC_FEATURES,
    best_profit_threshold,
    build_pipeline,
    evaluate,
    prepare_features,
    temporal_split,
)

train_model = importlib.import_module("src.02_train_model")


def _frame(n_days: int = 60, n_emp: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for e in range(n_emp):
        for d in range(n_days):
            enps = float(rng.integers(0, 11))
            hours = float(rng.uniform(4, 12))
            rows.append(
                {
                    "emp_id": f"EMP_{e:04d}",
                    "event_timestamp": start + timedelta(days=d),
                    "department": ["Engineering", "Data", "Sales"][e % 3],
                    "seniority_level": ["Junior", "Senior"][e % 2],
                    "work_mode": "Hybrid",
                    **{col: float(rng.normal()) for col in NUMERIC_FEATURES},
                    "enps_score": enps,
                    "daily_hours": hours,
                    TARGET_COL: int(enps <= 2 and hours > 9),
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Pure gate rule
# --------------------------------------------------------------------------------------
def _m(profit: float, auc: float) -> dict:
    return {"business_profit_eur": profit, "roc_auc": auc}


def test_should_promote_without_champion() -> None:
    assert train_model.should_promote(_m(0, 0.5), None)[0] is True


@pytest.mark.parametrize(
    ("challenger", "champion", "expected"),
    [
        (_m(100_000, 0.70), _m(90_000, 0.90), True),  # profit decides, not AUC
        (_m(90_000, 0.95), _m(100_000, 0.70), False),
        (_m(100_000, 0.80), _m(100_000, 0.75), True),  # tie -> higher ROC-AUC wins
        (_m(100_000, 0.80), _m(100_000, 0.80), False),  # exact tie keeps the champion
    ],
)
def test_should_promote_rule(challenger, champion, expected) -> None:
    assert train_model.should_promote(challenger, champion)[0] is expected


# --------------------------------------------------------------------------------------
# End to end against a throwaway sqlite registry
# --------------------------------------------------------------------------------------
@pytest.fixture()
def sqlite_registry(tmp_path, monkeypatch):
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    previous_uri = mlflow.get_tracking_uri()
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    mlflow.set_tracking_uri(tracking_uri)
    exp_id = mlflow.create_experiment("m2-test", artifact_location=(tmp_path / "art").as_uri())
    mlflow.set_experiment(experiment_id=exp_id)
    yield
    mlflow.set_tracking_uri(previous_uri)


def _log_candidate(pipeline, threshold: float, split) -> train_model.Candidate:
    from mlflow.models import infer_signature

    from src.common.churn_model import ChurnClassifier

    model = ChurnClassifier(pipeline, threshold, FEATURE_COLUMNS)
    X_valid = prepare_features(split.valid)
    proba = pipeline.predict_proba(X_valid)[:, 1]
    metrics = evaluate(split.valid[TARGET_COL], proba, threshold)
    example = X_valid.head(3)
    with mlflow.start_run() as run:
        info = mlflow.pyfunc.log_model(
            name="model",
            python_model=model,
            signature=infer_signature(example, model.predict(None, example)),
            pip_requirements=[],
        )
    return train_model.Candidate(
        "logistic_regression", run.info.run_id, info.model_uri, threshold, metrics
    )


def test_champion_gate_promotes_only_better_models(sqlite_registry) -> None:
    from mlflow import MlflowClient

    split = temporal_split(_frame(), "2026-02-15")
    pipe = build_pipeline("logistic_regression").fit(
        prepare_features(split.train), split.train[TARGET_COL]
    )
    proba = pipe.predict_proba(prepare_features(split.valid))[:, 1]
    tuned = best_profit_threshold(split.valid[TARGET_COL], proba)
    client = MlflowClient()

    # 1) No champion yet: a model that flags nobody (profit 0) still becomes v1.
    weak = _log_candidate(pipe, 1.01, split)
    assert train_model.champion_gate(weak, "churn", "champion", split) is True
    assert str(client.get_model_version_by_alias("churn", "champion").version) == "1"

    # 2) An equal challenger is logged but neither registered nor promoted.
    same = _log_candidate(pipe, 1.01, split)
    assert train_model.champion_gate(same, "churn", "champion", split) is False
    assert str(client.get_model_version_by_alias("churn", "champion").version) == "1"
    assert client.get_run(same.run_id).data.tags["champion_gate"] == "rejected"
    assert len(client.search_model_versions("name='churn'")) == 1

    # 3) A more profitable challenger is registered as v2 and takes over @champion.
    better = _log_candidate(pipe, tuned, split)
    assert better.metrics["business_profit_eur"] > 0
    assert train_model.champion_gate(better, "churn", "champion", split) is True
    champion = client.get_model_version_by_alias("churn", "champion")
    assert str(champion.version) == "2"
    assert champion.tags["source_run_id"] == better.run_id
