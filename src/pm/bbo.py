"""BBO-1s (top of book, 1-second snapshots) -> causal 1-minute features.

Pure numpy/pandas: no `databento` import, so it runs in any venv. Reading the
.dbn.zst files is the caller's job (scripts/bbo_minute_features.py).

Two layers, both causal:
  1. ``aggregate_bbo_rows``  — 1s rows -> one row per minute bucket. Bucket T
     holds rows with ts_recv in [T, T+1min): the same span as the 1m OHLCV bar
     opened at T, so a feature at T uses nothing after that bar's close.
  2. ``bbo_trailing_features`` — trailing windows over the minute grid of the
     bars (rows <= t only).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6
ROW_COLS = ("bid_px_00", "ask_px_00", "bid_sz_00", "ask_sz_00", "bid_ct_00", "ask_ct_00",
            "instrument_id", "side", "size")
MINUTE_COLS = ("rv1s", "absmove", "n_moves", "max_jump", "spread_mean", "spread_max",
               "wide_frac", "depth_mean", "imb_mean", "imb_std", "imb_last", "orders_mean",
               "buy_vol", "sell_vol", "n_rows", "mid_last")

# trailing feature groups (for ablations)
BBO_RV_COLS: tuple[str, ...] = (
    "b_lrv1s_5", "b_lrv1s_15", "b_lrv1s_60",
    "b_lmoves_5", "b_lmoves_15", "b_lmoves_60",
    "b_maxjump_15", "b_last",
)
BBO_BOOK_COLS: tuple[str, ...] = (
    "b_spread_5", "b_spread_15", "b_spread_60", "b_spread_max_15", "b_wide_15",
    "b_ldepth_5", "b_ldepth_60", "b_depth_ratio", "b_imb_5", "b_imbstd_5",
    "b_orders_5", "b_rows_5", "b_ltrade_5", "b_signed_5",
)
BBO_FEATURE_COLS: tuple[str, ...] = BBO_RV_COLS + BBO_BOOK_COLS


def aggregate_bbo_rows(
    df: pd.DataFrame,
    *,
    prev_mid: float = np.nan,
    prev_inst: int = -1,
    tick: float = 0.25,
    jump_pts: float = 15.0,
) -> tuple[pd.DataFrame, float, int]:
    """1s rows (index = tz-aware ts_recv, sorted) -> minute features.

    ``prev_mid`` / ``prev_inst`` carry the last row of the previous chunk so the
    first 1s change of a chunk is measured against an *earlier* quote.
    A mid change across a contract switch (instrument_id change) or larger than
    ``jump_pts`` is treated as a roll artefact and zeroed.
    Returns (minute frame, last mid, last instrument id).
    """
    df = df[df["bid_px_00"].notna() & df["ask_px_00"].notna()]
    df = df[(df["bid_px_00"] > 0) & (df["ask_px_00"] >= df["bid_px_00"])]
    if df.empty:
        return pd.DataFrame(columns=list(MINUTE_COLS)), prev_mid, prev_inst
    if not df.index.is_monotonic_increasing:
        raise ValueError("rows must be sorted by ts_recv")
    bid = df["bid_px_00"].to_numpy(float)
    ask = df["ask_px_00"].to_numpy(float)
    bsz = df["bid_sz_00"].to_numpy(float)
    asz = df["ask_sz_00"].to_numpy(float)
    bct = df["bid_ct_00"].to_numpy(float)
    act = df["ask_ct_00"].to_numpy(float)
    inst = df["instrument_id"].to_numpy()
    mid = (bid + ask) / 2.0

    dm = np.empty_like(mid)
    dm[0] = mid[0] - prev_mid if np.isfinite(prev_mid) else 0.0
    dm[1:] = mid[1:] - mid[:-1]
    chg = np.empty(len(inst), dtype=bool)
    chg[0] = inst[0] != prev_inst
    chg[1:] = inst[1:] != inst[:-1]
    dm[chg] = 0.0
    dm[np.abs(dm) > jump_pts] = 0.0

    tot = bsz + asz
    imb = np.where(tot > 0, (bsz - asz) / np.where(tot > 0, tot, 1.0), 0.0)
    spread = ask - bid
    side = df["side"].astype(str).to_numpy()
    size = df["size"].to_numpy(float)

    g = pd.DataFrame({
        "dm2": dm * dm, "dmabs": np.abs(dm), "moved": (dm != 0).astype(float),
        "spread": spread, "wide": (spread > tick * 1.5).astype(float),
        "depth": tot, "imb": imb, "ord": bct + act,
        "buy": np.where(side == "B", size, 0.0), "sell": np.where(side == "A", size, 0.0),
        "ones": 1.0, "mid": mid,
    }, index=df.index.floor("1min"))
    agg = g.groupby(level=0).agg(
        rv1s=("dm2", "sum"), absmove=("dmabs", "sum"), n_moves=("moved", "sum"),
        max_jump=("dmabs", "max"),
        spread_mean=("spread", "mean"), spread_max=("spread", "max"),
        wide_frac=("wide", "mean"), depth_mean=("depth", "mean"),
        imb_mean=("imb", "mean"), imb_std=("imb", "std"), imb_last=("imb", "last"),
        orders_mean=("ord", "mean"), buy_vol=("buy", "sum"), sell_vol=("sell", "sum"),
        n_rows=("ones", "sum"), mid_last=("mid", "last"),
    )
    agg.index.name = "time"
    return agg[list(MINUTE_COLS)].astype("float64"), float(mid[-1]), int(inst[-1])


def bbo_trailing_features(G: pd.DataFrame) -> pd.DataFrame:
    """Trailing-window features; ``G`` = minute frame reindexed to the bars index."""
    bb = pd.DataFrame(index=G.index)
    for w in (5, 15, 60):
        mp = max(2, w // 2)
        bb[f"b_lrv1s_{w}"] = np.log(np.sqrt(G["rv1s"].rolling(w, min_periods=mp).sum()) + EPS)
        bb[f"b_lmoves_{w}"] = np.log1p(G["n_moves"].rolling(w, min_periods=mp).sum())
        bb[f"b_spread_{w}"] = G["spread_mean"].rolling(w, min_periods=mp).mean()
    bb["b_spread_max_15"] = G["spread_max"].rolling(15, min_periods=8).max()
    bb["b_wide_15"] = G["wide_frac"].rolling(15, min_periods=8).mean()
    bb["b_ldepth_5"] = np.log(G["depth_mean"].rolling(5, min_periods=3).mean() + 1)
    bb["b_ldepth_60"] = np.log(G["depth_mean"].rolling(60, min_periods=30).mean() + 1)
    bb["b_depth_ratio"] = bb["b_ldepth_5"] - bb["b_ldepth_60"]
    bb["b_imb_5"] = G["imb_mean"].rolling(5, min_periods=3).mean()
    bb["b_imbstd_5"] = G["imb_std"].rolling(5, min_periods=3).mean()
    bb["b_orders_5"] = np.log(G["orders_mean"].rolling(5, min_periods=3).mean() + 1)
    bb["b_rows_5"] = G["n_rows"].rolling(5, min_periods=3).mean()
    tv_ = (G["buy_vol"] + G["sell_vol"]).rolling(5, min_periods=3).sum()
    bb["b_ltrade_5"] = np.log1p(tv_)
    bb["b_signed_5"] = (G["buy_vol"] - G["sell_vol"]).rolling(5, min_periods=3).sum() / (tv_ + 1)
    bb["b_maxjump_15"] = G["max_jump"].rolling(15, min_periods=8).max()
    bb["b_last"] = np.log(np.sqrt(G["rv1s"]) + EPS)
    return bb[list(BBO_FEATURE_COLS)]
