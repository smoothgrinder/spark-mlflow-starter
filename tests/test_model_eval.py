"""Milestone 2 tests: business metric, temporal split, threshold choice, @champion gate."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.common.model_eval import (
    INTERVENTION_COST_EUR,
    RETENTION_SAVINGS_EUR,
    business_profit_eur,
    decide_promotion,
    select_profit_threshold,
    temporal_split,
)


def _daily_frame(start: str, days: int) -> pd.DataFrame:
    ts = pd.date_range(start, periods=days, freq="D", tz="UTC")
    return pd.DataFrame({"emp_id": "EMP_0001", "event_timestamp": ts, "y": 0})


# --- business_profit_eur ---------------------------------------------------------------


def test_profit_counts_true_positives_minus_false_positives() -> None:
    y_true = np.array([1, 1, 0, 0, 1])
    y_pred = np.array([1, 0, 1, 1, 1])  # TP=2, FP=2, FN=1
    assert business_profit_eur(y_true, y_pred) == 2 * 13_000 - 2 * 2_000


def test_profit_constants_match_assignment() -> None:
    assert RETENTION_SAVINGS_EUR == 13_000
    assert INTERVENTION_COST_EUR == 2_000


def test_profit_is_zero_when_nobody_is_flagged() -> None:
    assert business_profit_eur(np.array([1, 0, 1]), np.array([0, 0, 0])) == 0.0


def test_profit_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        business_profit_eur(np.array([1, 0]), np.array([1]))


# --- temporal_split -------------------------------------------------------------------


def test_split_is_strictly_chronological_with_embargo() -> None:
    df = _daily_frame("2026-04-01", 60)  # 2026-04-01 .. 2026-05-30
    split = temporal_split(df, cutoff="2026-05-15", embargo_days=30)

    assert split.train["event_timestamp"].max() < pd.Timestamp("2026-04-15", tz="UTC")
    assert split.val["event_timestamp"].min() == pd.Timestamp("2026-05-15", tz="UTC")
    assert split.train["event_timestamp"].max() < split.val["event_timestamp"].min()


def test_split_without_embargo_keeps_every_row_once() -> None:
    df = _daily_frame("2026-05-01", 30)
    split = temporal_split(df, cutoff="2026-05-15", embargo_days=0)
    assert len(split.train) + len(split.val) == len(df)
    assert split.train["event_timestamp"].max() == pd.Timestamp("2026-05-14", tz="UTC")


def test_split_val_end_is_inclusive_and_drops_later_rows() -> None:
    df = _daily_frame("2026-04-01", 91)  # 2026-04-01 .. 2026-06-30
    split = temporal_split(df, cutoff="2026-05-15", embargo_days=30, val_end="2026-06-19")
    assert split.val["event_timestamp"].min() == pd.Timestamp("2026-05-15", tz="UTC")
    assert split.val["event_timestamp"].max() == pd.Timestamp("2026-06-19", tz="UTC")


def test_split_rejects_val_end_before_cutoff() -> None:
    df = _daily_frame("2026-04-01", 91)
    with pytest.raises(ValueError, match="val_end"):
        temporal_split(df, cutoff="2026-05-15", embargo_days=30, val_end="2026-05-01")


def test_split_does_not_mutate_input() -> None:
    df = _daily_frame("2026-05-01", 30)
    snapshot = df.copy()
    temporal_split(df, cutoff="2026-05-15", embargo_days=5)
    pd.testing.assert_frame_equal(df, snapshot)


def test_split_fails_closed_on_empty_side() -> None:
    df = _daily_frame("2026-05-01", 10)
    with pytest.raises(ValueError, match="empty"):
        temporal_split(df, cutoff="2026-06-01", embargo_days=0)


# --- select_profit_threshold ----------------------------------------------------------


def test_threshold_maximises_profit_on_separable_scores() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    choice = select_profit_threshold(y_true, proba)
    assert 0.3 < choice.threshold <= 0.8
    assert choice.profit_eur == 2 * 13_000


def test_threshold_prefers_flagging_nobody_when_every_flag_loses_money() -> None:
    y_true = np.array([0, 0, 0, 0])
    proba = np.array([0.9, 0.8, 0.7, 0.6])
    choice = select_profit_threshold(y_true, proba)
    assert choice.profit_eur == 0.0
    assert (proba >= choice.threshold).sum() == 0


# --- decide_promotion -----------------------------------------------------------------

GOOD = {"roc_auc": 0.75, "business_profit_eur": 500_000.0}


def test_first_model_is_promoted_when_it_passes_absolute_gates() -> None:
    decision = decide_promotion(challenger=GOOD, champion=None)
    assert decision.promote is True


def test_challenger_must_beat_champion_on_profit() -> None:
    worse = {"roc_auc": 0.80, "business_profit_eur": 400_000.0}
    assert decide_promotion(challenger=worse, champion=GOOD).promote is False
    better = {"roc_auc": 0.70, "business_profit_eur": 600_000.0}
    assert decide_promotion(challenger=better, champion=GOOD).promote is True


def test_tie_is_not_promoted() -> None:
    assert decide_promotion(challenger=dict(GOOD), champion=GOOD).promote is False


def test_gate_fails_closed_on_missing_metric() -> None:
    decision = decide_promotion(challenger={"roc_auc": 0.9}, champion=None)
    assert decision.promote is False
    assert "business_profit_eur" in decision.reason


def test_gate_rejects_model_below_absolute_floor() -> None:
    weak = {"roc_auc": 0.52, "business_profit_eur": 900_000.0}
    decision = decide_promotion(challenger=weak, champion=None)
    assert decision.promote is False
    assert "roc_auc" in decision.reason
