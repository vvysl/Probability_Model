#!/usr/bin/env python3
"""Does BBO-1s information improve ES volatility forecasts?

Target (per horizon h, minutes):  y = log( sqrt( sum_{i=1..h} r_{t+i}^2 ) ),
r = 1m close change in points (roll jumps clipped). Same target & rows for
every model, 2024-07..2026-07 (the BBO-1s span), time split 70/30 with purge.

Models (LightGBM regression unless noted):
  seasonal : mean y by Warsaw minute-of-day (train)           [no model]
  har_ols  : OLS on log trailing 1m-RV (5,15,60,390,1950)
  base     : LGBM on trailing 1m-RV + minute-of-day
  A        : LGBM on alphabet-84 + tv_pack(61) + base  (current features)
  base+bbo : base + BBO block
  B        : A + BBO block
Paired day-block bootstrap on MSE(A) - MSE(B).

Usage: python scripts/vol_forecast.py [--horizons 5,15,60] [--stride 2]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.bars import load_ohlcv  # noqa: E402
from pm.bbo import BBO_BOOK_COLS, BBO_RV_COLS, bbo_trailing_features  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--horizons", default="5,15,60")
ap.add_argument("--stride", type=int, default=2, help="train row stride")
ap.add_argument("--out", default="artifacts/predictability/vol_forecast.json")
args = ap.parse_args()
HORIZONS = [int(x) for x in args.horizons.split(",")]
WARSAW = ZoneInfo("Europe/Warsaw")
PARAMS = dict(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              n_jobs=10, verbosity=-1, random_state=0)
EPS = 1e-6

t0 = time.time()
bars = load_ohlcv(ROOT / "data/ES_1m.csv")
n_all = len(bars)
S = pd.read_csv(ROOT / "data/ES_bbo_1m.csv", index_col=0, parse_dates=True)
S.index = pd.DatetimeIndex(S.index).tz_convert("UTC") if S.index.tz else S.index.tz_localize("UTC")
lo, hi = S.index[0], S.index[-1]
pos = np.flatnonzero((bars.index >= lo) & (bars.index <= hi))
print(f"rows in BBO span: {len(pos):,}", flush=True)

# ---- full-history 1m series (rolling features need warm-up before `lo`) -------
close = bars["close"]
r = close.diff().clip(-15, 15).fillna(0.0)
r2 = r * r
base = pd.DataFrame(index=bars.index)
for w in (5, 15, 60, 390, 1950):
    base[f"lrv{w}"] = np.log(np.sqrt(r2.rolling(w, min_periods=w).sum()) + EPS)
hour_loc = bars.index.tz_convert(WARSAW)
mod = (hour_loc.hour * 60 + hour_loc.minute).to_numpy()
base["mod_sin"] = np.sin(2 * np.pi * mod / 1440)
base["mod_cos"] = np.cos(2 * np.pi * mod / 1440)
base["mod"] = mod
base["dow"] = hour_loc.dayofweek.to_numpy()
base_cols = list(base.columns)

# ---- BBO block (aligned to bars; trailing windows only; see pm.bbo) ------------
G = S.reindex(bars.index)
bb = bbo_trailing_features(G)
bb_cols = list(bb.columns)
rv_idx = [bb_cols.index(c) for c in BBO_RV_COLS]
book_idx = [bb_cols.index(c) for c in BBO_BOOK_COLS]

# ---- alphabet + tv features (positional alignment with full ES bars) -----------
A = pd.read_pickle(ROOT / "artifacts/run_tau45_n90/alphabet84.pkl")
T = pd.read_pickle(ROOT / "artifacts/run_tau45_n90_tv/tv_pack.pkl")
assert len(A) == len(T) == n_all
alpha = np.hstack([A.to_numpy(np.float32)[pos], T.to_numpy(np.float32)[pos]])
alpha_cols = list(A.columns) + list(T.columns)
del A, T

idx_pos = bars.index[pos]
Xb = base.iloc[pos].to_numpy(np.float32)
Xbb = bb.iloc[pos].to_numpy(np.float32)
n = len(pos)
cut = int(n * 0.7)
day = np.asarray(idx_pos.tz_convert(WARSAW).date)
print(f"features loaded {time.time()-t0:.0f}s; n={n:,} cut={idx_pos[cut].date()}", flush=True)


def mse(a, b):
    return float(np.mean((a - b) ** 2))


results = {"span": [str(idx_pos[0]), str(idx_pos[-1])], "holdout_start": str(idx_pos[cut]),
           "n": int(n), "horizons": {}}

for h in HORIZONS:
    th = time.time()
    fut = r2.rolling(h).sum().shift(-h)
    y_full = np.log(np.sqrt(fut) + EPS).to_numpy()
    y = y_full[pos]
    ok = np.isfinite(y) & (np.isfinite(Xbb).sum(axis=1) >= 0.7 * Xbb.shape[1]) & np.isfinite(Xb[:, :5]).all(axis=1)
    ii = np.arange(n)
    tr = ii[ok & (ii < cut - h)][:: args.stride]
    te = ii[ok & (ii >= cut)]
    ytr, yte = y[tr], y[te]
    var = float(np.var(yte))
    out: dict = {"n_train": int(len(tr)), "n_test": int(len(te)), "var_test": var}
    preds = {}

    # seasonal-only
    ms = pd.Series(ytr).groupby(Xb[tr, base_cols.index("mod")].astype(int)).mean()
    preds["seasonal"] = ms.reindex(Xb[te, base_cols.index("mod")].astype(int)).fillna(ytr.mean()).to_numpy()
    # HAR OLS
    har_idx = [base_cols.index(f"lrv{w}") for w in (5, 15, 60, 390, 1950)]
    Xh_tr, Xh_te = np.nan_to_num(Xb[tr][:, har_idx]), np.nan_to_num(Xb[te][:, har_idx])
    preds["har_ols"] = LinearRegression().fit(Xh_tr, ytr).predict(Xh_te)

    def fit(X_tr, X_te, name):
        m = lgb.LGBMRegressor(**PARAMS).fit(X_tr, ytr)
        preds[name] = m.predict(X_te)
        return m

    fit(Xb[tr], Xb[te], "base")
    fit(np.hstack([Xb[tr], Xbb[tr]]), np.hstack([Xb[te], Xbb[te]]), "base+bbo")
    XA_tr, XA_te = np.hstack([Xb[tr], alpha[tr]]), np.hstack([Xb[te], alpha[te]])
    mA = fit(XA_tr, XA_te, "A")
    XB_tr, XB_te = np.hstack([XA_tr, Xbb[tr]]), np.hstack([XA_te, Xbb[te]])
    mB = fit(XB_tr, XB_te, "B")
    fit(np.hstack([Xb[tr], Xbb[tr][:, rv_idx]]), np.hstack([Xb[te], Xbb[te][:, rv_idx]]), "base+bbo_rv")
    fit(np.hstack([Xb[tr], Xbb[tr][:, book_idx]]), np.hstack([Xb[te], Xbb[te][:, book_idx]]), "base+bbo_book")
    fit(np.hstack([XA_tr, Xbb[tr][:, rv_idx]]), np.hstack([XA_te, Xbb[te][:, rv_idx]]), "A+bbo_rv")

    for k, p in preds.items():
        out[k] = {"r2": 1 - mse(yte, p) / var, "rmse": float(np.sqrt(mse(yte, p)))}

    # paired day-block bootstrap of MSE(A) - MSE(B) (and base vs base+bbo)
    d_days = day[te]
    uniq, inv = np.unique(d_days, return_inverse=True)
    rng = np.random.default_rng(0)

    def boot(pa, pb, B=1000):
        e = (yte - pa) ** 2 - (yte - pb) ** 2
        s = np.bincount(inv, weights=e, minlength=len(uniq))
        c = np.bincount(inv, minlength=len(uniq)).astype(float)
        diffs = []
        for _ in range(B):
            pick = rng.integers(0, len(uniq), len(uniq))
            diffs.append(s[pick].sum() / c[pick].sum())
        return float(e.mean()), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]

    out["mse_gain_A_minus_B"] = dict(zip(("mean", "ci95"), boot(preds["A"], preds["B"])))
    out["mse_gain_base_minus_basebbo"] = dict(zip(("mean", "ci95"), boot(preds["base"], preds["base+bbo"])))
    out["mse_gain_A_minus_Arv"] = dict(zip(("mean", "ci95"), boot(preds["A"], preds["A+bbo_rv"])))
    out["mse_gain_Arv_minus_B"] = dict(zip(("mean", "ci95"), boot(preds["A+bbo_rv"], preds["B"])))
    out["mse_gain_base_minus_basebook"] = dict(zip(("mean", "ci95"), boot(preds["base"], preds["base+bbo_book"])))

    # which BBO features does B use? gain share
    names = base_cols + alpha_cols + bb_cols
    gain = pd.Series(mB.booster_.feature_importance("gain"), index=names)
    out["B_bbo_gain_share"] = float(gain[bb_cols].sum() / gain.sum())
    out["B_top_features"] = {k: float(v / gain.sum()) for k, v in gain.sort_values(ascending=False).head(8).items()}

    results["horizons"][str(h)] = out
    row = "  ".join(f"{k}={out[k]['r2']:.4f}" for k in preds)
    g1, g2 = out["mse_gain_A_minus_B"], out["mse_gain_base_minus_basebbo"]
    print(f"h={h:>3} R2: {row}\n      MSE(A)-MSE(B)={g1['mean']:+.5f} CI95[{g1['ci95'][0]:+.5f},{g1['ci95'][1]:+.5f}]"
          f" | MSE(base)-MSE(base+bbo)={g2['mean']:+.5f} CI95[{g2['ci95'][0]:+.5f},{g2['ci95'][1]:+.5f}]"
          f" | BBO gain share in B={out['B_bbo_gain_share']:.3f}  [{time.time()-th:.0f}s]", flush=True)
    for key, lab in (("mse_gain_A_minus_Arv", "A -> A+rv"), ("mse_gain_Arv_minus_B", "A+rv -> B (book on top)"),
                     ("mse_gain_base_minus_basebook", "base -> base+book")):
        g = out[key]
        print(f"      {lab:24s} MSE gain={g['mean']:+.5f} CI95[{g['ci95'][0]:+.5f},{g['ci95'][1]:+.5f}]", flush=True)
    dest = ROOT / args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=1))

print(f"done {(time.time()-t0)/60:.1f} min")
