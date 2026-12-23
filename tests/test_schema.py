"""Synthetic OHLCV schema + scaffold readiness smoke tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pm.data.bars import REQUIRED_COLUMNS, load_ohlcv, make_synthetic_ohlcv, normalize_ohlcv
from pm.state.catalog import DEFAULT_STATE_IDS, V1_STATE_IDS
from pm.state.registry import build_state_matrix, list_state_ids
from pm.targets.registry import list_target_ids


def test_synthetic_ohlcv_schema():
    bars = make_synthetic_ohlcv(n=32, seed=1)
    assert list(bars.columns) == list(REQUIRED_COLUMNS)
    assert isinstance(bars.index, pd.DatetimeIndex)
    assert bars.index.tz is not None
    assert bars.index.is_monotonic_increasing
    assert not bars.index.has_duplicates
    assert bars["high"].ge(bars[["open", "close"]].max(axis=1)).all()
    assert bars["low"].le(bars[["open", "close"]].min(axis=1)).all()


def test_normalize_rejects_missing_columns():
    raw = make_synthetic_ohlcv(n=8).reset_index().drop(columns=["volume"])
    with pytest.raises(ValueError, match="missing OHLCV"):
        normalize_ohlcv(raw)


def test_load_ohlcv_roundtrip(tmp_path: Path):
    bars = make_synthetic_ohlcv(n=16, seed=2)
    path = tmp_path / "sample.csv"
    bars.reset_index().to_csv(path, index=False)
    loaded = load_ohlcv(path)
    # CSV round-trip drops DatetimeIndex.freq; compare values only.
    pd.testing.assert_frame_equal(
        loaded, bars, check_freq=False, check_exact=False, rtol=1e-12
    )


def test_core_registries_populated():
    assert set(DEFAULT_STATE_IDS).issubset(set(list_state_ids()))
    assert len(V1_STATE_IDS) == 30
    assert len(DEFAULT_STATE_IDS) == 84
    assert "atr_barrier_first" in list_target_ids()
    assert "atr_barrier_touch" in list_target_ids()
    assert "entry_quality" in list_target_ids()
    assert "position_action" in list_target_ids()
    assert "ternary_displacement" in list_target_ids()


def test_build_state_matrix_empty_ids():
    bars = make_synthetic_ohlcv(n=10)
    X = build_state_matrix(bars, [])
    assert X.empty
    assert len(X) == len(bars)




