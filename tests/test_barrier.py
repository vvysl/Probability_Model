"""ATR barrier targets + train (first = primary, touch = legacy)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pm.data.bars import make_synthetic_ohlcv
from pm.targets.atr_barrier import (
    LABEL_DOWN_FIRST,
    LABEL_NONE,
    LABEL_UP_FIRST,
    AtrBarrierFirstTarget,
    AtrBarrierTouchTarget,
)
from pm.targets.registry import list_target_ids


def test_targets_registered():
    ids = list_target_ids()
    assert "atr_barrier_first" in ids
    assert "atr_barrier_touch" in ids


def test_first_barrier_labels():
    bars = make_synthetic_ohlcv(n=400, seed=41)
    tgt = AtrBarrierFirstTarget(horizon=90, atr_period=14, barrier_tau=4.5)
    y = tgt.compute(bars)
    assert list(y.columns) == ["first_h90"]
    assert y["first_h90"].iloc[-90:].isna().all()
    valid = y["first_h90"].dropna()
    assert set(valid.unique()).issubset(
        {LABEL_DOWN_FIRST, LABEL_NONE, LABEL_UP_FIRST}
    )


def test_touch_still_works():
    bars = make_synthetic_ohlcv(n=400, seed=41)
    tgt = AtrBarrierTouchTarget(horizon=90, barrier_tau=4.5)
    y = tgt.compute(bars)
    assert list(y.columns) == ["hit_up_h90", "hit_down_h90"]


def test_first_no_lookahead():
    bars = make_synthetic_ohlcv(n=120, seed=42)
    tgt = AtrBarrierFirstTarget(horizon=10, barrier_tau=0.5)
    y0 = tgt.compute(bars)
    t = 40
    bars2 = bars.copy()
    j = t + 10 + 5
    bars2.iloc[j, bars2.columns.get_loc("high")] += 50.0
    y1 = tgt.compute(bars2)
    assert y0["first_h10"].iloc[t] == y1["first_h10"].iloc[t]




