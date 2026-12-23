"""Remove contract-roll jumps from continuous 1m futures bars.

The continuous series switches contract at 00:00 UTC, i.e. inside the trading
session, so the calendar spread shows up as a fake one-minute price jump.
A roll is the first bar of a UTC date that follows the previous bar within
`max_gap_min` minutes and opens more than `z_min` times the trailing mean
|1m change| away from the previous close. Prices are shifted additively so the
jump is zero (the holder of a position never earns the spread).
Rolls that coincide with a weekend or a holiday break cannot be told from a
real gap and are left alone; positions never span those breaks.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def roll_mask(bars: pd.DataFrame, z_min: float = 3.0, max_gap_min: float = 10.0) -> np.ndarray:
    """Boolean mask of the first bar after each in-session roll. Index must be UTC."""
    t = pd.DatetimeIndex(bars.index).as_unit("ns")
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    chg = np.abs(np.r_[0.0, np.diff(c)])
    scale = pd.Series(chg).rolling(20000, min_periods=500).mean().shift(1).to_numpy()
    jump = np.abs(np.r_[0.0, o[1:] - c[:-1]])
    day = t.asi8 // 86_400_000_000_000
    new_day = np.r_[False, np.diff(day) > 0]
    gap = np.r_[np.inf, np.diff(t.asi8) / 60e9]
    with np.errstate(invalid="ignore"):
        return new_day & (gap <= max_gap_min) & (jump > z_min * scale)


def remove_rolls(bars: pd.DataFrame, **kw) -> pd.DataFrame:
    """OHLC shifted so roll jumps vanish; the latest contract keeps its real price.

    Use differences of these prices for P&L and `close_raw` for price levels.
    """
    mask = roll_mask(bars, **kw)
    o, c = bars["open"].to_numpy(float), bars["close"].to_numpy(float)
    jump = np.where(mask, np.r_[0.0, o[1:] - c[:-1]], 0.0)
    offset = jump.sum() - np.cumsum(jump)  # add later jumps to earlier prices
    out = bars.copy()
    out["close_raw"] = bars["close"]
    for k in ("open", "high", "low", "close"):
        out[k] = bars[k].to_numpy(float) + offset
    out["roll"] = mask
    return out


def remove_rolls_ratio(bars: pd.DataFrame, **kw) -> pd.DataFrame:
    """OHLC rescaled so roll jumps vanish; use for features.

    Later rolls multiply all earlier prices by one constant, so any feature that
    does not change when prices are rescaled carries no information about future
    rolls (an additive shift would leak through percentage returns).
    Bars at non-positive prices (CL, April 2020) are dropped.
    """
    pos = (bars[["open", "high", "low", "close"]] > 0).all(axis=1)
    b = bars[pos]
    mask = roll_mask(b, **kw)
    o, c = b["open"].to_numpy(float), b["close"].to_numpy(float)
    logj = np.where(mask, np.log(np.r_[1.0, o[1:] / c[:-1]]), 0.0)
    f = np.exp(logj.sum() - np.cumsum(logj))
    out = b.copy()
    for k in ("open", "high", "low", "close"):
        out[k] = b[k].to_numpy(float) * f
    return out
