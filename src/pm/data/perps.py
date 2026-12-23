"""Crypto perpetuals: 1-minute bars and funding stored as .npz (ts in ms or ns, float columns)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pm.data.bars import normalize_ohlcv


def _index(ts: np.ndarray) -> pd.DatetimeIndex:
    ts = np.asarray(ts, dtype="int64")
    unit = "ns" if ts.size and ts.max() > 10**16 else "ms"
    return pd.DatetimeIndex(pd.to_datetime(ts, unit=unit, utc=True)).as_unit("ns")


def load_perp_1m(path: Path | str) -> pd.DataFrame:
    """npz with ts, open, high, low, close, volume (+ optional extra columns kept as is)."""
    z = np.load(path)
    cols = {k: z[k] for k in z.files if k != "ts"}
    d = pd.DataFrame(cols, index=_index(z["ts"]))
    d.index.name = "time"
    extra = [c for c in d.columns if c not in ("open", "high", "low", "close", "volume")]
    out = normalize_ohlcv(d[~d.index.duplicated()])
    return out.join(d.loc[~d.index.duplicated(), extra]) if extra else out


def load_funding(path: Path | str) -> pd.Series:
    """npz with ts, rate: funding rate per settlement, indexed by settlement time."""
    z = np.load(path)
    s = pd.Series(z["rate"].astype(float), index=_index(z["ts"]), name="funding")
    return s[~s.index.duplicated()].sort_index()
