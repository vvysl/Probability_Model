"""Continuous 1-minute futures bars (CSV: time,open,high,low,close,volume) with roll jumps removed."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pm.data.bars import normalize_ohlcv
from pm.data.rolls import remove_rolls, remove_rolls_ratio


def load_futures_1m(root: str, cache_dir: Path | str, rolls: str | None = "shift") -> pd.DataFrame:
    """Bars of `root` from `cache_dir/{root}_1m.csv`, UTC index, duplicates dropped.

    rolls: "shift" (prices, P&L), "ratio" (features), None (raw, roll jumps stay in the series).
    """
    d = pd.read_csv(Path(cache_dir) / f"{root}_1m.csv")
    d = d.drop_duplicates("time", keep="first")
    b = normalize_ohlcv(d)
    if rolls == "shift":
        return remove_rolls(b)
    if rolls == "ratio":
        return remove_rolls_ratio(b)
    if rolls is None:
        return b
    raise ValueError(f"rolls must be 'shift', 'ratio' or None, got {rolls!r}")
