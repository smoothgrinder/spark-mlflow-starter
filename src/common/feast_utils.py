"""Helpers around Feast retrieval shared by training and verification code."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    from feast import FeatureStore

ENTITY_KEYS: tuple[str, str] = ("emp_id", "event_timestamp")

# Feast's `file` offline store joins every entity row with *all* feature rows of the same
# emp_id before picking the latest one <= event_timestamp, so memory grows with
# (entity rows x history per employee): ~20 MB per 1,000 rows here. The full T0 spine
# (211k rows) does not fit into an 8 GB Docker VM in one call; chunks of 25k do.
DEFAULT_CHUNK_ROWS = 25_000


class FeatureRetrievalError(RuntimeError):
    """Feast returned a result that does not line up with the requested entity rows."""


def get_historical_features_chunked(
    store: FeatureStore,
    entity_df: pd.DataFrame,
    features: Sequence[str],
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
) -> pd.DataFrame:
    """Point-in-time join in chunks, returned in the input's row order.

    Feature columns are merged back onto `entity_df` by (emp_id, event_timestamp), so any
    extra spine columns (e.g. the label) stay attached to the right row even though Feast
    does not guarantee output order. Keys must be unique in `entity_df`.
    """
    if chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be positive, got {chunk_rows}")
    if entity_df.empty:
        raise ValueError("entity_df is empty")
    keys = list(ENTITY_KEYS)
    if entity_df.duplicated(keys).any():
        raise ValueError("entity_df has duplicate (emp_id, event_timestamp) keys")

    request = entity_df[keys]
    parts = [
        store.get_historical_features(
            entity_df=request.iloc[start : start + chunk_rows], features=list(features)
        ).to_df()
        for start in range(0, len(request), chunk_rows)
    ]
    fetched = pd.concat(parts, ignore_index=True)
    if len(fetched) != len(entity_df):
        raise FeatureRetrievalError(
            f"Feast returned {len(fetched)} rows for {len(entity_df)} requested rows"
        )

    feature_cols = [c for c in fetched.columns if c not in keys]
    return entity_df.merge(fetched[[*keys, *feature_cols]], on=keys, how="left", validate="1:1")
