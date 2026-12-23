"""
Position-action research target (cascade head — not live policy).

After a hypothetical barrier entry at next-bar open, classify the mid-horizon
path into a coarse action label:

  -1  cut / reduce  — MAE dominates early (adverse ≥ 0.5 τ ATR before MFE)
   0  hold          — otherwise / ambiguous
  +1  trail / press — MFE dominates early (favorable ≥ 0.5 τ ATR before MAE)

This is a joint research head for later cascade strategy design; it is **not**
wired into ``side_edge_q90`` live consumption.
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

LABEL_CUT = -1
LABEL_HOLD = 0
LABEL_TRAIL = 1


class PositionActionTarget:
    """Ternary position-action labels on barrier geometry."""

    def __init__(
        self,
        horizon: int = DEFAULT_HORIZON,
        atr_period: int = DEFAULT_ATR_PERIOD,
        barrier_tau: float = DEFAULT_BARRIER_TAU,
        early_frac: float = 0.5,
        target_id: str = "position_action",
    ) -> None:
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        if barrier_tau <= 0:
            raise ValueError("barrier_tau must be > 0")
        if not 0.0 < early_frac <= 1.0:
            raise ValueError("early_frac must be in (0, 1]")
        self._id = target_id
        self.horizon = int(horizon)
        self.atr_period = int(atr_period)
        self.barrier_tau = float(barrier_tau)
        self.early_frac = float(early_frac)

    @property
    def id(self) -> str:
        return self._id

    @property
    def horizons(self) -> Sequence[int]:
        return (self.horizon,)

    def column_name(self) -> str:
        return f"position_action_h{self.horizon}"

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
        valid = np.isfinite(atr_t) & np.isfinite(c_t)

        # Unsigned early excursion vs 0.5 τ ATR from decision close.
        thr = self.early_frac * self.barrier_tau * atr_t
        early_k = max(1, int(round(n * self.early_frac)))
        early_h = win_h[:, :early_k]
        early_l = win_l[:, :early_k]
        # Unsigned path view: up-move vs down-move early excursions.
        # Cascade strategies later condition on favored side.
        up_exc = early_h.max(axis=1) - c_t
        dn_exc = c_t - early_l.min(axis=1)

        labels = np.full(t_end, float(LABEL_HOLD))
        trail = (up_exc >= thr) & (up_exc > dn_exc)
        cut = (dn_exc >= thr) & (dn_exc > up_exc)
        labels[trail] = float(LABEL_TRAIL)
        labels[cut] = float(LABEL_CUT)
        labels = np.where(valid, labels, np.nan)
        y[:t_end] = labels
        return pd.DataFrame({col: y}, index=bars.index)
