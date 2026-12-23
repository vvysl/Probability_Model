"""Trading-window rules: when a position may be open."""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_flat_mask(index: pd.DatetimeIndex, start: str, end: str, tz: str) -> np.ndarray:
    """True for bars inside the daily no-position window [start, end) in local time `tz`.

    start/end as "HH:MM"; a window that crosses midnight (start > end) is supported.
    """
    loc = index.tz_convert(tz)
    m = (loc.hour * 60 + loc.minute).to_numpy()
    s = int(start[:2]) * 60 + int(start[3:])
    e = int(end[:2]) * 60 + int(end[3:])
    if e == 0:
        e = 24 * 60
    return (m >= s) & (m < e) if s < e else (m >= s) | (m < e)


def exit_before_window_mask(index: pd.DatetimeIndex, start: str, tz: str) -> np.ndarray:
    """True for the last bar before each daily window start (local time `start`, e.g. "22:45").

    A position must be closed at that bar's close. Works across data gaps: a bar is marked when the
    next bar (or the end of data) lies at or after the next window start.
    """
    loc = index.tz_convert(tz).tz_localize(None)  # wall clock, so DST days keep the local start time
    h, m = int(start[:2]), int(start[3:])
    s_today = loc.normalize() + pd.Timedelta(hours=h, minutes=m)
    nxt_start = s_today.where(loc < s_today, s_today + pd.Timedelta(days=1)).asi8
    nxt_bar = np.r_[loc.asi8[1:], np.iinfo("int64").max]
    return nxt_bar >= nxt_start
