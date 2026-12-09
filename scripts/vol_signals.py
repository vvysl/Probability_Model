#!/usr/bin/env python3
"""Out-of-sample volatility forecasts for the breakout backtest.

Model: LightGBM on trailing 1m-RV + minute-of-day + BBO realized-variance block
(`base+bbo_rv` in vol_forecast.py). Target: log sqrt(sum r^2) over the next h
minutes (points). Split over the BBO span by time:
    train [0, 60%) minus purge h | val [60%, 70%) | test [70%, 100%)
Only val/test rows are written; the model never sees them.

Row at bar T uses data up to the close of bar T, so the decision time is
T + 1 minute.

Usage: python scripts/vol_signals.py [--root ES] [--horizons 15,60]
Output: data/{ROOT}_vol_signals.csv  (time, decision_time, h, sigma_pts, split)
"""
from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.bars import load_ohlcv  # noqa: E402
from pm.bbo import BBO_RV_COLS, bbo_trailing_features  # noqa: E402
from pm.instruments import spec  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="ES")
ap.add_argument("--horizons", default="15,60")
ap.add_argument("--relative", action="store_true",
                help="predict log RV relative to trailing 60m RV (scale-free; robust to regime shifts)")
ap.add_argument("--out", default=None)
args = ap.parse_args()
ROOT_SYM = args.root
HORIZONS = [int(x) for x in args.horizons.split(",")]
CLIP = spec(ROOT_SYM)["ret_clip"]
WARSAW = ZoneInfo("Europe/Warsaw")
EPS = 1e-6
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              n_jobs=10, verbosity=-1, random_state=0)

t0 = time.time()
bars = load_ohlcv(ROOT / f"data/{ROOT_SYM}_1m.csv")
S = pd.read_csv(ROOT / f"data/{ROOT_SYM}_bbo_1m.csv", index_col=0, parse_dates=True)
S.index = pd.DatetimeIndex(S.index).tz_convert("UTC") if S.index.tz else S.index.tz_localize("UTC")
# only minutes with BBO coverage (CL has a year-long hole in 2025)
pos = np.flatnonzero(bars.index.isin(S.index))

r = bars["close"].diff().clip(-CLIP, CLIP).fillna(0.0)
# minutes since previous bar; a window crossing a halt/weekend (gap > 10 min)
# gets no target: the strategy never holds across a halt, and gap moves are not
# what the intraday forecast is for.
gap_min = pd.Series(np.r_[np.nan, np.diff(bars.index.asi8) / 6e10], index=bars.index)
r2 = r * r
X = pd.DataFrame(index=bars.index)
for w in (5, 15, 60, 390, 1950):
    X[f"lrv{w}"] = np.log(np.sqrt(r2.rolling(w, min_periods=w).sum()) + EPS)
loc = bars.index.tz_convert(WARSAW)
mod = (loc.hour * 60 + loc.minute).to_numpy()
X["mod_sin"], X["mod_cos"], X["mod"] = np.sin(2 * np.pi * mod / 1440), np.cos(2 * np.pi * mod / 1440), mod
X["dow"] = loc.dayofweek.to_numpy()
bb = bbo_trailing_features(S.reindex(bars.index))[list(BBO_RV_COLS)]
X = pd.concat([X, bb], axis=1)
if args.relative:
    # fully scale-free inputs: every RV level becomes a ratio to the trailing
    # 60m RV (logs subtract); absolute lrv60 is dropped. Trees then never need
    # to extrapolate to vol levels unseen in training (CL 2026 regime shift).
    anchor_full = X["lrv60"].copy()
    for c in [c for c in X.columns if c.startswith(("lrv", "b_lrv1s_")) or c == "b_last"]:
        X[c] = X[c] - anchor_full
    X["b_maxjump_15"] = np.log(X["b_maxjump_15"] + EPS) - anchor_full
    X = X.drop(columns=["lrv60"])
    X["_anchor"] = anchor_full
X = X.iloc[pos]
Xv = X.to_numpy(np.float32)
idx = bars.index[pos]
n = len(pos)
c60, c70 = int(n * 0.6), int(n * 0.7)
print(f"n={n:,}  val starts {idx[c60]}  test starts {idx[c70]}", flush=True)

out = []
for h in HORIZONS:
    y = np.log(np.sqrt(r2.rolling(h).sum().shift(-h)) + EPS).to_numpy()[pos]
    no_halt = (gap_min.rolling(h).max().shift(-h) <= 10).to_numpy()[pos]
    y = np.where(no_halt, y, np.nan)
    ok = np.isfinite(y) & np.isfinite(Xv[:, :4]).all(axis=1) & (np.isfinite(Xv).sum(axis=1) >= 0.7 * Xv.shape[1])
    ii = np.arange(n)
    tr = ii[ok & (ii < c60 - h)][::2]
    anchor = Xv[:, list(X.columns).index("_anchor")].astype(float) if args.relative else np.zeros(n)
    feat = [i for i, c in enumerate(X.columns) if c != "_anchor"]
    m = lgb.LGBMRegressor(**PARAMS).fit(Xv[tr][:, feat], y[tr] - anchor[tr])
    ev = ii[(ii >= c60) & np.isfinite(Xv[:, :4]).all(axis=1)]
    pred = m.predict(Xv[ev][:, feat]) + anchor[ev]
    yy = y[ev]
    fin = np.isfinite(yy)
    for name, sl in (("val", ev < c70), ("test", ev >= c70)):
        k = sl & fin
        r2s = 1 - np.mean((yy[k] - pred[k]) ** 2) / np.var(yy[k])
        print(f"h={h:>3} {name:4s} R2={r2s:.4f}  n={k.sum():,}", flush=True)
    out.append(pd.DataFrame({
        "time": idx[ev], "decision_time": idx[ev] + pd.Timedelta(minutes=1), "h": h,
        "sigma_pts": np.exp(pred), "split": np.where(ev < c70, "val", "test"),
    }))

res = pd.concat(out, ignore_index=True)
dest = ROOT / (args.out or f"data/{ROOT_SYM}_vol_signals.csv")
res.to_csv(dest, index=False)
print(res.groupby(["h", "split"])["sigma_pts"].describe().round(3).to_string())
print(f"-> {dest}  [{time.time()-t0:.0f}s]")
