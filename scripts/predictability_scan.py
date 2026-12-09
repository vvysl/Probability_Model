#!/usr/bin/env python3
"""Where is there any predictable signal at all?

For several horizons h, fit LightGBM on the first 70% of history (purged) and
score the last 30%:
  * direction : P(close[t+h] > close[t])           -> AUC
  * magnitude : |close[t+h]-close[t]| / ATR14[t]   -> Spearman vs prediction
Results are broken down by Warsaw hour of the decision bar. A shuffled-label
control checks the harness (AUC must be ~0.5). Features: alphabet-84 cache
(+ tv_pack cache) only, all causal.

Usage: python scripts/predictability_scan.py [--small] [--horizons 5,15,30]
Output: artifacts/predictability/scan.json (+ printed tables)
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
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.bars import load_ohlcv  # noqa: E402
from pm.vol import atr  # noqa: E402

WARSAW = ZoneInfo("Europe/Warsaw")
ALPHA = ROOT / "artifacts/run_tau45_n90/alphabet84.pkl"
TV = ROOT / "artifacts/run_tau45_n90_tv/tv_pack.pkl"

ap = argparse.ArgumentParser()
ap.add_argument("--small", action="store_true", help="debug: tiny sample")
ap.add_argument("--horizons", default="5,15,30,60,90,240")
ap.add_argument("--train-stride", type=int, default=4)
ap.add_argument("--hold-stride", type=int, default=3)
ap.add_argument("--out", default="artifacts/predictability")
args = ap.parse_args()
HORIZONS = [int(x) for x in args.horizons.split(",")]
TRAIN_FRAC = 0.7

PARAMS = dict(
    n_estimators=300 if not args.small else 60,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=300,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=5.0,
    n_jobs=10,
    verbosity=-1,
    random_state=0,
)

t0 = time.time()
print("loading bars…", flush=True)
bars = load_ohlcv(ROOT / "data/ES_1m.csv")
n = len(bars)
close = bars["close"].to_numpy(float)
a14 = atr(bars, period=14).to_numpy(float)
hour = np.asarray(bars.index.tz_convert(WARSAW).hour)

cut = int(n * TRAIN_FRAC)
if args.small:
    keep = np.arange(cut - 200_000, cut + 100_000)
    base_idx = keep
else:
    base_idx = np.arange(n)

print("loading features…", flush=True)
A = pd.read_pickle(ALPHA)
assert len(A) == n
T = pd.read_pickle(TV)
assert len(T) == n
cols = list(A.columns) + list(T.columns)
X = np.empty((n, len(cols)), dtype=np.float32) if not args.small else None
if args.small:
    X = np.hstack([A.to_numpy(np.float32)[base_idx], T.to_numpy(np.float32)[base_idx]])
    # remap to local index space
    sub_close, sub_a14, sub_hour = close[base_idx], a14[base_idx], hour[base_idx]
    close, a14, hour = sub_close, sub_a14, sub_hour
    n = len(base_idx)
    cut = int(n * TRAIN_FRAC)
else:
    X[:, : A.shape[1]] = A.to_numpy(np.float32)
    X[:, A.shape[1] :] = T.to_numpy(np.float32)
del A, T
print(f"features {X.shape} loaded in {time.time()-t0:.0f}s", flush=True)

rng = np.random.default_rng(0)
results: dict = {"horizons": {}, "config": {"n_rows": int(n), "train_frac": TRAIN_FRAC,
                                             "n_features": int(X.shape[1]),
                                             "train_stride": args.train_stride,
                                             "hold_stride": args.hold_stride}}


def fwd_z(h: int) -> np.ndarray:
    z = np.full(n, np.nan)
    z[: n - h] = (close[h:] - close[: n - h]) / a14[: n - h]
    return z


for h in HORIZONS:
    th = time.time()
    z = fwd_z(h)
    ok = np.isfinite(z)
    tr = np.flatnonzero(ok & (np.arange(n) < cut - h))[:: args.train_stride]
    ho = np.flatnonzero(ok & (np.arange(n) >= cut))[:: args.hold_stride]
    ytr_dir = (z[tr] > 0).astype(int)
    yho_dir = (z[ho] > 0).astype(int)
    keep_tr = z[tr] != 0
    keep_ho = z[ho] != 0
    # effective independent samples ~ holdout bars / h (labels overlap)
    n_eff_total = (n - cut) / h

    clf = lgb.LGBMClassifier(**PARAMS).fit(X[tr][keep_tr], ytr_dir[keep_tr])
    p_dir = clf.predict_proba(X[ho][keep_ho])[:, 1]
    y_dir = yho_dir[keep_ho]
    auc = roc_auc_score(y_dir, p_dir)
    se = np.sqrt(1.0 / (3.0 * n_eff_total))  # AUC SE under H0 (balanced), n_eff samples
    rec: dict = {"dir_auc": float(auc), "dir_auc_se": float(se), "dir_z": float((auc - 0.5) / se),
                 "n_train": int(keep_tr.sum()), "n_hold": int(keep_ho.sum()),
                 "n_eff_hold": float(n_eff_total)}

    # tradeability: gross edge by confidence tier, in ATR units and ES points
    conf = np.abs(p_dir - 0.5)
    sgn = np.where(p_dir > 0.5, 1.0, -1.0)
    zh, ah = z[ho][keep_ho], a14[ho][keep_ho]
    gross = sgn * zh
    tiers = {}
    for q in (0.0, 0.5, 0.9, 0.99):
        m = conf >= np.quantile(conf, q)
        tiers[str(q)] = {"n": int(m.sum()), "hit": float((gross[m] > 0).mean()),
                         "gross_atr": float(gross[m].mean()),
                         "gross_pts": float((gross[m] * ah[m]).mean()),
                         "atr_pts": float(ah[m].mean())}
    rec["tiers"] = tiers
    # magnitude: clipped |z|
    mag_tr = np.clip(np.abs(z[tr]), 0, 8)
    mag_ho = np.abs(z[ho])
    reg = lgb.LGBMRegressor(**PARAMS).fit(X[tr], mag_tr)
    p_mag = reg.predict(X[ho])
    rho = spearmanr(p_mag, mag_ho).correlation
    # seasonality-only baseline: mean |z| by Warsaw hour from train
    hmean = np.array([mag_tr[hour[tr] == k].mean() if (hour[tr] == k).any() else np.nan for k in range(24)])
    base = hmean[hour[ho]]
    rho_base = spearmanr(base, mag_ho, nan_policy="omit").correlation
    rec.update({"mag_spearman": float(rho), "mag_spearman_hour_baseline": float(rho_base)})

    # per Warsaw hour
    per_hour = {}
    hh = hour[ho]
    hh_dir = hh[keep_ho]
    for k in range(24):
        m = hh_dir == k
        m2 = hh == k
        if m.sum() < 500 or len(np.unique(y_dir[m])) < 2:
            continue
        a_k = roc_auc_score(y_dir[m], p_dir[m])
        se_k = np.sqrt(1.0 / (3.0 * n_eff_total * m.sum() / keep_ho.sum()))
        per_hour[k] = {"auc": float(a_k), "z": float((a_k - 0.5) / se_k), "n": int(m.sum()),
                       "mag_rho": float(spearmanr(p_mag[m2], mag_ho[m2]).correlation)}
    rec["per_hour"] = per_hour
    cells = [v["z"] for v in per_hour.values()]
    rec["hour_cells_abs_z_gt_3_4"] = int(sum(abs(c) > 3.4 for c in cells))
    rec["hour_cells_total"] = len(cells)

    # control (first two horizons only): shuffled labels must give AUC ~0.5
    if h == HORIZONS[0] or h == HORIZONS[min(2, len(HORIZONS) - 1)]:
        yshuf = rng.permutation(ytr_dir[keep_tr])
        c2 = lgb.LGBMClassifier(**PARAMS).fit(X[tr][keep_tr], yshuf)
        rec["control_shuffled_auc"] = float(roc_auc_score(y_dir, c2.predict_proba(X[ho][keep_ho])[:, 1]))

    results["horizons"][str(h)] = rec
    print(f"h={h:>3}  dirAUC={auc:.4f} (z={rec['dir_z']:+.1f})  magRho={rho:.3f} "
          f"(hour-only {rho_base:.3f})  cells|z|>3.4: {rec['hour_cells_abs_z_gt_3_4']}/{len(cells)}"
          f"  ctrl={rec.get('control_shuffled_auc','-')}  [{time.time()-th:.0f}s]", flush=True)
    for q, t in tiers.items():
        print(f"      top{(1-float(q))*100:>5.1f}%  n={t['n']:>7}  hit={t['hit']:.3f}  gross={t['gross_pts']:+.3f} pts "
              f"({t['gross_atr']:+.3f} ATR)  ATR={t['atr_pts']:.2f} pts", flush=True)
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / ("scan_small.json" if args.small else "scan.json")).write_text(json.dumps(results, indent=1))

print(f"done in {(time.time()-t0)/60:.1f} min")
