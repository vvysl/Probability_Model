"""
Entry-quality research target (cascade head — not live policy).

Label 1 = decisive first-barrier with a clean path: the favored side is hit
first and the opposite barrier is never touched before that hit.
Label 0 = none / same-bar ambiguity / messy path (opposite touched earlier or
equal time).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from pm.targets.atr_barrier import (
    DEFAULT_ATR_PERIOD,
    DEFAULT_BARRIER_TAU,
    DEFAULT_HORIZON,
)
from pm.features.vol import atr


class EntryQualityTarget:
    """Binary entry-quality label aligned to atr_barrier_first geometry."""

    def __init__(
        self,
        horizon: int = DEFAULT_HORIZON,
        atr_period: int = DEFAULT_ATR_PERIOD,
        barrier_tau: float = DEFAULT_BARRIER_TAU,
        target_id: str = "entry_quality",
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if barrier_tau <= 0:
            raise ValueError("barrier_tau must be > 0")
        self._id = target_id
        self.horizon = int(horizon)
        self.atr_period = int(atr_period)
        self.barrier_tau = float(barrier_tau)

    @property
    def id(self) -> str:
        return self._id

    @property
    def horizons(self) -> Sequence[int]:
        return (self.horizon,)

    def column_name(self) -> str:
        return f"entry_quality_h{self.horizon}"

    def compute(self, bars: pd.DataFrame) -> pd.DataFrame:
        if not {"high", "low", "close"}.issubset(bars.columns):
            raise ValueError("bars must include high, low, close")

        n = self.horizon
        high = bars["high"].to_numpy(dtype=float)
        low = bars["low"].to_numpy(dtype=float)
        close = bars["close"].to_numpy(dtype=float)
        scale = atr(bars, period=self.atr_period).to_numpy(dtype=float)
        scale = np.where(scale > 0, scale, np.nan)

        N = len(bars)
        y = np.full(N, np.nan)
        col = self.column_name()
        if N <= n + 1:
            return pd.DataFrame({col: y}, index=bars.index)

        t_end = N - n
        win_h = sliding_window_view(high, n)[1 : t_end + 1]
        win_l = sliding_window_view(low, n)[1 : t_end + 1]
        atr_t = scale[:t_end]
        c_t = close[:t_end]
        up_thr = c_t + self.barrier_tau * atr_t
        down_thr = c_t - self.barrier_tau * atr_t
        valid = np.isfinite(atr_t) & np.isfinite(c_t)

        up_hit = win_h >= up_thr[:, None]
        down_hit = win_l <= down_thr[:, None]
        has_up = up_hit.any(axis=1)
        has_down = down_hit.any(axis=1)
        fu = np.where(has_up, np.argmax(up_hit, axis=1), n + 1)
        fd = np.where(has_down, np.argmax(down_hit, axis=1), n + 1)

        # Clean up-first: up before down. Clean down-first: down before up.
        clean = ((fu < fd) & has_up) | ((fd < fu) & has_down)
        labels = np.where(clean, 1.0, 0.0)
        labels = np.where(valid, labels, np.nan)
        y[:t_end] = labels
        return pd.DataFrame({col: y}, index=bars.index)
