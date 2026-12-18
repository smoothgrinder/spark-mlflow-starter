"""Helpers for memory-safe Feast historical retrieval on the local (file/dask) offline store."""

from __future__ import annotations

from datetime import timedelta

import pandas as pd

from src.common.features import TIMESTAMP_COL


def get_historical_features_chunked(
    store,
    entity_df: pd.DataFrame,
    features: list[str],
    chunk_days: int = 14,
) -> pd.DataFrame:
    """Run `store.get_historical_features` over consecutive time windows of `entity_df`.

    Feast's file offline store joins every entity row with *all* feature rows of the same
    key before applying the point-in-time / TTL filter. On full T0 (~176 daily snapshots per
    employee) that intermediate grows to tens of millions of rows and exhausts the Docker VM.
    Chunking the entity rows by time keeps the join small; each chunk is still an ordinary
    point-in-time-correct Feast join, so results are identical. Original row order is kept.
    """
    if entity_df.empty:
        return store.get_historical_features(entity_df=entity_df, features=features).to_df()

    ordered = entity_df.reset_index(drop=True).copy()
    ordered["__row_id"] = range(len(ordered))
    ts = pd.to_datetime(ordered[TIMESTAMP_COL], utc=True)
    start = ts.min().floor("D")
    bucket = ((ts - start) // timedelta(days=chunk_days)).astype(int)

    parts = []
    for _, chunk in ordered.groupby(bucket, sort=True):
        parts.append(store.get_historical_features(entity_df=chunk, features=features).to_df())
    result = pd.concat(parts, ignore_index=True).sort_values("__row_id")
    return result.drop(columns="__row_id").reset_index(drop=True)
