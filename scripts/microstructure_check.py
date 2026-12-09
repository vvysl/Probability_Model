#!/usr/bin/env python3
"""Is the 5-minute direction signal bid/ask-bounce microstructure?

Same model/features/split as predictability_scan.py (h=5). Hypothesis: if the
edge is a bounce between bid and ask, it should vanish once the entry price is
taken later than close[t]. Entry variants (exit is always 5 bars after entry
bar, except open1 which exits at close[t+5]):
  close0 : enter close[t], exit close[t+5]      (scan baseline)
  open1  : enter open[t+1], exit close[t+5]     (act on the next bar)
  close1 : enter close[t+1], exit close[t+6]
  close2 : enter close[t+2], exit close[t+7]
  close5 : enter close[t+5], exit close[t+10]
Also: one-feature reversal baselines and night vs day split (Warsaw).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.bars import load_ohlcv  # noqa: E402
from pm.vol import atr  # noqa: E402

H = 5
WARSAW = ZoneInfo("Europe/Warsaw")
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=300,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              n_jobs=10, verbosity=-1, random_state=0)

bars = load_ohlcv(ROOT / "data/ES_1m.csv")
n = len(bars)
o = bars["open"].to_numpy(float)
c = bars["close"].to_numpy(float)
a14 = atr(bars, period=14).to_numpy(float)
hour = np.asarray(bars.index.tz_convert(WARSAW).hour)
night = (hour >= 22) | (hour < 7)
day = (hour >= 9) & (hour < 22)
cut = int(n * 0.7)

A = pd.read_pickle(ROOT / "artifacts/run_tau45_n90/alphabet84.pkl")
T = pd.read_pickle(ROOT / "artifacts/run_tau45_n90_tv/tv_pack.pkl")
X = np.empty((n, A.shape[1] + T.shape[1]), dtype=np.float32)
X[:, : A.shape[1]] = A.to_numpy(np.float32)
X[:, A.shape[1] :] = T.to_numpy(np.float32)
del A, T


def shifted(arr: np.ndarray, k: int) -> np.ndarray:
    out = np.full(n, np.nan)
    if k >= 0:
        out[: n - k] = arr[k:]
    return out


# (entry price series, exit price series) per variant
variants = {
    "close0": (shifted(c, 0), shifted(c, H)),
    "open1": (shifted(o, 1), shifted(c, H)),
    "close1": (shifted(c, 1), shifted(c, H + 1)),
    "close2": (shifted(c, 2), shifted(c, H + 2)),
    "close5": (shifted(c, 5), shifted(c, H + 5)),
}
idx = np.arange(n)
res: dict = {}


def eval_variant(name: str, entry: np.ndarray, exit_: np.ndarray):
    pnl = exit_ - entry                       # points, long
    ok = np.isfinite(pnl) & np.isfinite(a14)
    tr = idx[ok & (idx < cut - H - 10)][::4]
    ho = idx[ok & (idx >= cut)][::3]
    ytr, yho = pnl[tr] > 0, pnl[ho] > 0
    k_tr, k_ho = pnl[tr] != 0, pnl[ho] != 0
    clf = lgb.LGBMClassifier(**PARAMS).fit(X[tr][k_tr], ytr[k_tr].astype(int))
    p = clf.predict_proba(X[ho][k_ho])[:, 1]
    y = yho[k_ho].astype(int)
    g = np.where(p > 0.5, 1.0, -1.0) * pnl[ho][k_ho]
    conf = np.abs(p - 0.5)
    top = conf >= np.quantile(conf, 0.9)
    hh = ho[k_ho]
    out = {"auc": float(roc_auc_score(y, p)), "hit": float((g > 0).mean()),
           "gross_pts": float(g.mean()), "top10_hit": float((g[top] > 0).mean()),
           "top10_gross_pts": float(g[top].mean()),
           "long_gross_pts": float(pnl[ho][k_ho].mean()),
           "auc_night": float(roc_auc_score(y[night[hh]], p[night[hh]])),
           "auc_day": float(roc_auc_score(y[day[hh]], p[day[hh]])),
           "n": int(len(y))}
    return out


t0 = time.time()
for name, (e, x) in variants.items():
    res[name] = eval_variant(name, e, x)
    r = res[name]
    print(f"{name:7s} AUC={r['auc']:.4f} (night {r['auc_night']:.3f} / day {r['auc_day']:.3f})  "
          f"hit={r['hit']:.3f} gross={r['gross_pts']:+.3f} (long {r['long_gross_pts']:+.3f})  "
          f"top10%: hit={r['top10_hit']:.3f} gross={r['top10_gross_pts']:+.3f} pts  [{time.time()-t0:.0f}s]",
          flush=True)

# one-feature reversal baselines vs close0 label
pnl0 = shifted(c, H) - c
ok0 = np.isfinite(pnl0)
ho = idx[ok0 & (idx >= cut)][::3]
y0 = (pnl0[ho] > 0)
keep = pnl0[ho] != 0
base = {}
feats = {
    "-ret1": -(c - np.r_[np.nan, c[:-1]]),
    "-ret3": -(c - np.r_[[np.nan] * 3, c[:-3]]),
    "-ret5": -(c - np.r_[[np.nan] * 5, c[:-5]]),
    "close_in_bar(low=1)": -(c - o) / np.where((bars["high"].to_numpy() - bars["low"].to_numpy()) > 0,
                                              bars["high"].to_numpy() - bars["low"].to_numpy(), np.nan),
}
for k, f in feats.items():
    m = np.isfinite(f[ho]) & keep
    base[k] = float(roc_auc_score(y0[m], f[ho][m]))
    print(f"single feature {k:20s} AUC={base[k]:.4f}")
res["single_feature_auc"] = base
# lag-1 autocorrelation of 1m close changes (negative => bounce/reversal)
d = np.diff(c)
mask = np.isfinite(d[1:]) & np.isfinite(d[:-1])
res["lag1_autocorr_1m"] = float(np.corrcoef(d[1:][mask], d[:-1][mask])[0, 1])
print("lag-1 autocorr of 1m close changes:", round(res["lag1_autocorr_1m"], 4))
out = ROOT / "artifacts/predictability"
out.mkdir(parents=True, exist_ok=True)
(out / "microstructure.json").write_text(json.dumps(res, indent=1))
