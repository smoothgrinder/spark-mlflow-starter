"""Tests for chunked Feast historical retrieval (no running Feast needed)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.common.feast_utils import (
    FeatureRetrievalError,
    get_historical_features_chunked,
)


class _Job:
    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df

    def to_df(self) -> pd.DataFrame:
        return self._df


class FakeStore:
    """Mimics Feast: returns the requested rows plus a feature, in a *different* order."""

    def __init__(self, drop_rows: int = 0) -> None:
        self.calls: list[int] = []
        self.drop_rows = drop_rows

    def get_historical_features(self, entity_df: pd.DataFrame, features: list[str]) -> _Job:
        self.calls.append(len(entity_df))
        out = entity_df[["emp_id", "event_timestamp"]].copy()
        out["feat"] = out["emp_id"].str[-1].astype(int) * 10
        out = out.iloc[::-1]  # Feast does not promise to keep input order
        return _Job(out.iloc[self.drop_rows :].reset_index(drop=True))


def _spine(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "emp_id": [f"EMP_000{i}" for i in range(n)],
            "event_timestamp": pd.date_range("2026-01-01", periods=n, freq="D", tz="UTC"),
            "churned_within_30d": [i % 2 for i in range(n)],
        }
    )


def test_result_keeps_input_order_and_extra_columns_aligned() -> None:
    spine = _spine(5)
    out = get_historical_features_chunked(FakeStore(), spine, ["fv:feat"], chunk_rows=2)

    pd.testing.assert_frame_equal(out[spine.columns], spine)
    assert out["feat"].tolist() == [0, 10, 20, 30, 40]


def test_requests_are_split_into_chunks() -> None:
    store = FakeStore()
    get_historical_features_chunked(store, _spine(5), ["fv:feat"], chunk_rows=2)
    assert store.calls == [2, 2, 1]


def test_missing_rows_from_store_raise() -> None:
    with pytest.raises(FeatureRetrievalError, match="rows"):
        get_historical_features_chunked(FakeStore(drop_rows=1), _spine(4), ["fv:feat"])


@pytest.mark.parametrize("chunk_rows", [0, -5])
def test_non_positive_chunk_size_is_rejected(chunk_rows: int) -> None:
    with pytest.raises(ValueError, match="chunk_rows"):
        get_historical_features_chunked(FakeStore(), _spine(3), ["fv:feat"], chunk_rows=chunk_rows)


def test_empty_spine_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        get_historical_features_chunked(FakeStore(), _spine(0), ["fv:feat"])
