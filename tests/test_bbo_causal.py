"""Causality guards for BBO-1s minute features (pm.data.bbo).

Layer 1 (1s rows -> minute buckets): a bucket T must hold only rows with
ts_recv in [T, T+1min); minutes before a cut must not change when later rows
are removed; chunked processing with carry must equal one pass.
Layer 2 (trailing windows on the minute grid): values at rows <= t must not
change when rows after t are removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from pm.data.bbo import BBO_FEATURE_COLS, MINUTE_COLS, aggregate_bbo_rows, bbo_trailing_features


def _rows(n_sec: int = 3 * 3600, seed: int = 0, roll_at: int | None = 5000) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    secs = np.sort(rng.choice(np.arange(n_sec), size=int(n_sec * 0.9), replace=False))
    ts = pd.Timestamp("2025-03-03 13:00", tz="UTC") + pd.to_timedelta(secs, unit="s")
    ts = ts + pd.to_timedelta(rng.uniform(0, 0.9, len(secs)), unit="s")  # sub-second jitter
    mid = 5000 + np.cumsum(rng.choice([-0.25, 0, 0, 0.25], len(secs)))
    inst = np.full(len(secs), 1001)
    if roll_at is not None:
        inst[roll_at:] = 1002
        mid[roll_at:] += 40.0  # calendar-spread gap at the roll
    half = np.where(rng.random(len(secs)) < 0.85, 0.125, 0.375)
    return pd.DataFrame({
        "bid_px_00": mid - half, "ask_px_00": mid + half,
        "bid_sz_00": rng.integers(1, 60, len(secs)), "ask_sz_00": rng.integers(1, 60, len(secs)),
        "bid_ct_00": rng.integers(1, 20, len(secs)), "ask_ct_00": rng.integers(1, 20, len(secs)),
        "instrument_id": inst, "side": rng.choice(["A", "B", "N"], len(secs)),
        "size": rng.integers(1, 10, len(secs)),
    }, index=pd.DatetimeIndex(ts, name="ts_recv"))


def _frame_equal(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12, atol=1e-12)


def test_bucket_boundaries():
    T = pd.Timestamp("2025-03-03 14:00", tz="UTC")
    idx = pd.DatetimeIndex([T - pd.Timedelta("1ms"), T, T + pd.Timedelta("59.999s"),
                            T + pd.Timedelta("60s")])
    df = pd.DataFrame({"bid_px_00": 100.0, "ask_px_00": 100.25, "bid_sz_00": 1, "ask_sz_00": 1,
                       "bid_ct_00": 1, "ask_ct_00": 1, "instrument_id": 1, "side": "N",
                       "size": 0}, index=idx)
    agg, _, _ = aggregate_bbo_rows(df)
    assert agg.loc[T - pd.Timedelta("1min"), "n_rows"] == 1
    assert agg.loc[T, "n_rows"] == 2  # T and T+59.999s
    assert agg.loc[T + pd.Timedelta("1min"), "n_rows"] == 1


@pytest.mark.parametrize("cut_sec", [1234.5, 5000.2, 9000.7])
def test_aggregation_truncation(cut_sec):
    rows = _rows()
    full, _, _ = aggregate_bbo_rows(rows)
    cut = rows.index[0].floor("1min") + pd.Timedelta(seconds=cut_sec)
    trunc, _, _ = aggregate_bbo_rows(rows[rows.index < cut])
    done = full.index < cut.floor("1min")  # minutes fully before the cut
    _frame_equal(full[done], trunc[trunc.index < cut.floor("1min")])


def test_chunk_carry_equals_single_pass():
    rows = _rows()
    full, _, _ = aggregate_bbo_rows(rows)
    split = rows.index[0].floor("1min") + pd.Timedelta(minutes=70)  # minute boundary
    a, pm_, pi_ = aggregate_bbo_rows(rows[rows.index < split])
    b, _, _ = aggregate_bbo_rows(rows[rows.index >= split], prev_mid=pm_, prev_inst=pi_)
    _frame_equal(full, pd.concat([a, b]))


def test_roll_gap_not_counted_as_volatility():
    rows = _rows(roll_at=5000)
    agg, _, _ = aggregate_bbo_rows(rows)
    assert agg["max_jump"].max() < 1.0  # the +40 roll gap was zeroed
    assert list(agg.columns) == list(MINUTE_COLS)


@pytest.mark.parametrize("cut_min", [40, 95, 170])
def test_trailing_truncation(cut_min):
    agg, _, _ = aggregate_bbo_rows(_rows())
    grid = pd.date_range(agg.index[0], agg.index[-1], freq="1min")
    G = agg.reindex(grid)
    full = bbo_trailing_features(G)
    t = grid[cut_min]
    trunc = bbo_trailing_features(G[G.index <= t])
    _frame_equal(full[full.index <= t], trunc)
    assert list(full.columns) == list(BBO_FEATURE_COLS)
    assert full.iloc[70:].notna().mean().min() > 0.8  # features are actually populated


def test_trailing_harness_detects_leak():
    """Sanity: a forward-looking transform must fail the same comparison."""
    agg, _, _ = aggregate_bbo_rows(_rows())
    G = agg.copy()
    full = G["rv1s"].shift(-1)
    trunc = G["rv1s"].iloc[:100].shift(-1)
    assert not np.allclose(full.iloc[:100].to_numpy(), trunc.to_numpy(), equal_nan=True)
