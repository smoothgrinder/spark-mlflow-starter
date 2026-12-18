"""Evaluation logic for Milestone 2: business metric, temporal split, threshold, promotion gate.

All functions are pure (no I/O, no mutation of inputs) so they can be unit-tested and reused
by `src/02_train_model.py` and `notebooks/sandbox.ipynb`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

RETENTION_SAVINGS_EUR = 13_000.0  # EUR 15,000 replacement cost avoided - EUR 2,000 intervention
INTERVENTION_COST_EUR = 2_000.0  # paid for every flagged employee (TP and FP)

PRIMARY_METRIC = "business_profit_eur"
# Absolute floors a challenger must clear even when no champion exists ("fail closed").
PROMOTION_GATES: dict[str, float] = {
    "roc_auc": 0.60,
    PRIMARY_METRIC: 0.0,
}


@dataclass(frozen=True)
class TemporalSplit:
    train: pd.DataFrame
    val: pd.DataFrame


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    profit_eur: float


@dataclass(frozen=True)
class PromotionDecision:
    promote: bool
    reason: str


def business_profit_eur(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """TP * 13,000 - FP * 2,000 (EUR)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same length: {y_true.shape} vs {y_pred.shape}"
        )
    flagged = y_pred == 1
    tp = int(np.sum(flagged & (y_true == 1)))
    fp = int(np.sum(flagged & (y_true == 0)))
    return tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR


def _utc_day(value: str | pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def temporal_split(
    df: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    ts_col: str = "event_timestamp",
    embargo_days: int = 30,
    val_end: str | pd.Timestamp | None = None,
) -> TemporalSplit:
    """Train on rows before `cutoff - embargo_days`, validate on rows at/after `cutoff`.

    `val_end` (inclusive day) cuts the validation period short. The last days of a panel
    have the least time for a departure to be recorded, so their labels are the least
    reliable.

    The embargo equals the label horizon (30 days): a label at day t depends on terminations
    up to t+30, so training rows closer than that to the cutoff would peek into the
    validation period, and in production those labels would not be known yet anyway.
    """
    cutoff_ts = _utc_day(cutoff)
    train_end = cutoff_ts - pd.Timedelta(days=embargo_days)

    train = df.loc[df[ts_col] < train_end].copy()
    in_val = df[ts_col] >= cutoff_ts
    if val_end is not None:
        val_end_ts = _utc_day(val_end)
        if val_end_ts < cutoff_ts:
            raise ValueError(f"val_end {val_end_ts.date()} is before cutoff {cutoff_ts.date()}")
        in_val &= df[ts_col] < val_end_ts + pd.Timedelta(days=1)
    val = df.loc[in_val].copy()
    if train.empty or val.empty:
        raise ValueError(
            f"temporal split produced an empty side (train={len(train)}, val={len(val)}) "
            f"for cutoff={cutoff_ts.date()} embargo_days={embargo_days}"
        )
    return TemporalSplit(train=train, val=val)


def select_profit_threshold(
    y_true: np.ndarray, proba: np.ndarray, grid: np.ndarray | None = None
) -> ThresholdChoice:
    """Pick the probability threshold that maximises business profit.

    The candidate set always contains a threshold above every score ("flag nobody", profit 0),
    so a model that only loses money is never forced to flag anyone.
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba, dtype=float)
    candidates = np.unique(proba) if grid is None else np.asarray(grid, dtype=float)
    candidates = np.append(candidates, np.nextafter(proba.max(initial=1.0), np.inf))

    best = ThresholdChoice(threshold=float(candidates[-1]), profit_eur=0.0)
    for threshold in candidates:
        profit = business_profit_eur(y_true, (proba >= threshold).astype(int))
        if profit > best.profit_eur:
            best = ThresholdChoice(threshold=float(threshold), profit_eur=profit)
    return best


def decide_promotion(
    challenger: Mapping[str, float],
    champion: Mapping[str, float] | None,
    gates: Mapping[str, float] = PROMOTION_GATES,
) -> PromotionDecision:
    """Promote only if the challenger clears every absolute gate and beats the champion.

    Missing metrics fail the gate. Ties keep the current champion.
    """
    for name, floor in gates.items():
        value = challenger.get(name)
        if value is None or not np.isfinite(value):
            return PromotionDecision(False, f"challenger metric '{name}' is missing")
        if value < floor:
            return PromotionDecision(False, f"challenger {name}={value:.4f} < floor {floor}")

    if champion is None:
        return PromotionDecision(True, "no current champion; challenger clears all gates")

    champ_value = champion.get(PRIMARY_METRIC)
    if champ_value is None:
        return PromotionDecision(True, f"champion has no '{PRIMARY_METRIC}'; challenger wins")
    chall_value = challenger[PRIMARY_METRIC]
    if chall_value > champ_value:
        return PromotionDecision(
            True, f"{PRIMARY_METRIC}: challenger {chall_value:,.0f} > champion {champ_value:,.0f}"
        )
    return PromotionDecision(
        False, f"{PRIMARY_METRIC}: challenger {chall_value:,.0f} <= champion {champ_value:,.0f}"
    )
