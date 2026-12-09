#!/usr/bin/env python3
"""Direction predictability across 9 futures and horizons from 1 hour to 5 days.

Question: on which market and time scale (if any) does OHLCV-only direction
prediction beat trading costs?

Data: continuous 1m closes (Quanqora databento cache) for ES NQ YM RTY GC SI CL
ZN 6E. 1m changes are clipped at 40x the trailing mean |change| (residual roll
jumps), cumulated, and sampled at each UTC hour end. Steps are trading hours on
the union calendar of all markets (weekends are skipped).

Features at hour t (all causal): own vol-normalised returns over 1h..~3 months,
short/long vol ratio, position in the 20-day range, hour, weekday, plus 1h/4h/
1d/5d normalised returns of all 9 markets (cross-asset lead-lag).
Target: sign of the next-h-hour change. One pooled LightGBM per horizon
(market id as a feature), train on the first 70% of time (purged by h), test on
the rest.

Baselines on the same test rows: always long; time-series momentum
sign(5d return) and sign(20d return).
Per market and horizon: AUC with SE from n_eff = n/h, and edge per trade in
ticks, gross and net of one round trip (1 tick spread + commission).

Usage: python scripts/multi_horizon_scan.py [--horizons 1,4,23,115]
Output: artifacts/predictability/multi_horizon_scan.json (+ printed tables)
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
PANEL = ROOT / "artifacts/predictability/hourly_panel.pkl"

# tick size, USD per tick, approx commission+fees per round trip (USD)
MARKETS = {
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
OWN_L = (1, 4, 23, 115, 460, 1380)
X_L = (1, 4, 23, 115)
TRAIN_FRAC = 0.7

ap = argparse.ArgumentParser()
ap.add_argument("--horizons", default="1,4,23,115")
ap.add_argument("--rebuild", action="store_true")
args = ap.parse_args()
HORIZONS = [int(x) for x in args.horizons.split(",")]
t0 = time.time()


def hourly(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = pd.Series(np.r_[0.0, np.diff(c)])
    mad = d.abs().rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    n_clip = int((d.abs().to_numpy() > lim).sum())
    p = c[0] + np.cumsum(np.clip(d.to_numpy(), -lim, lim))
    s = pd.Series(p, index=t).groupby(t.dt.floor("h").to_numpy()).last()
    s.index = pd.DatetimeIndex(s.index, tz="UTC") if s.index.tz is None else s.index
    print(f"  {root}: {len(df):,} 1m -> {len(s):,} h, clipped {n_clip}", flush=True)
    return s


if PANEL.exists() and not args.rebuild:
    P_own = pd.read_pickle(PANEL)
else:
    print("building hourly panel…", flush=True)
    P_own = pd.DataFrame({r: hourly(r) for r in MARKETS})  # NaN where market has no bar
    PANEL.parent.mkdir(parents=True, exist_ok=True)
    P_own.to_pickle(PANEL)
P_own = P_own.sort_index()
active = P_own.notna()
P = P_own.ffill()
H = P.index
nH = len(H)
print(f"panel {P.shape}, {H[0]} -> {H[-1]} [{time.time()-t0:.0f}s]", flush=True)

# per-market hourly vol (points), estimated on own trading hours only
vol = pd.DataFrame(index=H, columns=list(MARKETS), dtype=float)
for r in MARKETS:
    own = P_own[r].dropna()
    vol[r] = own.diff().ewm(span=460, min_periods=200).std().reindex(H).ffill()
vol_s = pd.DataFrame({r: P_own[r].dropna().diff().ewm(span=23, min_periods=20).std().reindex(H).ffill()
                      for r in MARKETS})


def nret(r: str, L: int) -> pd.Series:
    return (P[r] - P[r].shift(L)) / (vol[r] * np.sqrt(L))


xcols = {f"x_{m}_{L}": nret(m, L) for m in MARKETS for L in X_L}
hours = H.hour.to_numpy()
dows = H.dayofweek.to_numpy()

blocks = []
for i, r in enumerate(MARKETS):
    f = pd.DataFrame(index=H)
    for L in OWN_L:
        f[f"own_{L}"] = nret(r, L)
    f["volratio"] = np.log(vol_s[r] / vol[r])
    lo, hi = P[r].rolling(460, min_periods=100).min(), P[r].rolling(460, min_periods=100).max()
    f["range20"] = (P[r] - lo) / (hi - lo)
    f["hour"], f["dow"], f["mkt"] = hours, dows, i
    for k, v in xcols.items():
        f[k] = v
    for h in HORIZONS:
        fwd = P[r].shift(-h) - P[r]
        # target window must end on a bar of this market and inside the data
        end_ok = active[r].shift(-h, fill_value=False)
        f[f"fwd_{h}"] = fwd.where(end_ok)
    f["vol"] = vol[r]
    f["pos"] = np.arange(nH)
    f = f[active[r].to_numpy() & f["vol"].notna().to_numpy() & f["own_460"].notna().to_numpy()]
    f["root"] = r
    blocks.append(f)
D = pd.concat(blocks)
del blocks
feat = [c for c in D.columns if not c.startswith(("fwd_", "root")) and c not in ("vol", "pos")]
cut_pos = int(nH * TRAIN_FRAC)
print(f"rows {len(D):,}, features {len(feat)}, test from {H[cut_pos]} [{time.time()-t0:.0f}s]", flush=True)

PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=2000,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
              n_jobs=10, verbosity=-1, random_state=0)
Xall = D[feat].to_numpy(np.float32)
pos_all = D["pos"].to_numpy()
roots = D["root"].to_numpy()
out: dict = {"test_start": str(H[cut_pos]), "horizons": {}}
rng = np.random.default_rng(0)


def edge(sig: np.ndarray, fwd: np.ndarray, tick: float, cost_ticks: float, h: int) -> dict:
    g = sig * fwd / tick
    n_eff = len(g) / h
    m, sd = g.mean(), g.std()
    return {"gross_ticks": float(m), "net_ticks": float(m - cost_ticks),
            "t_gross": float(m / (sd / np.sqrt(n_eff))), "t_net": float((m - cost_ticks) / (sd / np.sqrt(n_eff))),
            "hit": float((g > 0).mean())}


for h in HORIZONS:
    th = time.time()
    y = D[f"fwd_{h}"].to_numpy()
    ok = np.isfinite(y) & (y != 0)
    tr = ok & (pos_all < cut_pos - h)
    te = ok & (pos_all >= cut_pos)
    clf = lgb.LGBMClassifier(**PARAMS).fit(Xall[tr], (y[tr] > 0).astype(int))
    p = clf.predict_proba(Xall[te])[:, 1]
    imp = sorted(zip(feat, clf.booster_.feature_importance("gain")), key=lambda t: -t[1])[:10]
    rec = {"top_features": [[a, float(b)] for a, b in imp], "markets": {}}
    if h == HORIZONS[0]:
        c2 = lgb.LGBMClassifier(**PARAMS).fit(Xall[tr], rng.permutation((y[tr] > 0).astype(int)))
        rec["control_shuffled_auc"] = float(roc_auc_score((y[te] > 0), c2.predict_proba(Xall[te])[:, 1]))
    Dte = D.loc[te, ["root", "own_115", "own_460"]].assign(p=p, fwd=y[te])
    print(f"\n=== h={h}h  (train {tr.sum():,} / test {te.sum():,})  ctrl={rec.get('control_shuffled_auc', '-')}"
          f"  [{time.time()-th:.0f}s]")
    print(f"{'mkt':4s} {'n':>7s} {'AUC':>6s} {'z':>5s} | {'cost':>5s} | {'model g/net':>13s} {'t':>5s} | "
          f"{'long':>7s} {'t':>5s} | {'tsm5d':>7s} {'t':>5s} | {'tsm20d':>7s} {'t':>5s}  (ticks/trade)")
    for r, (tick, tv, fee) in MARKETS.items():
        g = Dte[Dte.root == r]
        if len(g) < 50 * h:
            continue
        cost = 1.0 + fee / tv
        yy, pp = g["fwd"].to_numpy(), g["p"].to_numpy()
        auc = roc_auc_score(yy > 0, pp)
        n_eff = len(g) / h
        z = (auc - 0.5) / np.sqrt(1 / (3 * n_eff))
        em = edge(np.where(pp > 0.5, 1.0, -1.0), yy, tick, cost, h)
        el = edge(np.ones(len(g)), yy, tick, cost, h)
        e5 = edge(np.sign(g["own_115"].to_numpy()), yy, tick, cost, h)
        e20 = edge(np.sign(g["own_460"].to_numpy()), yy, tick, cost, h)
        # top-confidence 20%
        conf = np.abs(pp - 0.5)
        mtop = conf >= np.quantile(conf, 0.8)
        et = edge(np.where(pp[mtop] > 0.5, 1.0, -1.0), yy[mtop], tick, cost, h)
        rec["markets"][r] = {"n": int(len(g)), "auc": float(auc), "z": float(z), "cost_ticks": cost,
                             "model": em, "model_top20": et, "long": el, "tsmom_5d": e5, "tsmom_20d": e20,
                             "move_ticks_mean_abs": float(np.abs(yy).mean() / tick)}
        print(f"{r:4s} {len(g):7d} {auc:6.3f} {z:+5.1f} | {cost:5.2f} | {em['gross_ticks']:+6.2f}/{em['net_ticks']:+6.2f} "
              f"{em['t_net']:+5.1f} | {el['net_ticks']:+7.2f} {el['t_net']:+5.1f} | {e5['net_ticks']:+7.2f} {e5['t_net']:+5.1f}"
              f" | {e20['net_ticks']:+7.2f} {e20['t_net']:+5.1f}   |move|={np.abs(yy).mean()/tick:.0f}t "
              f"top20%: {et['net_ticks']:+.2f} (t {et['t_net']:+.1f})", flush=True)
    print("top features:", ", ".join(f"{a}" for a, _ in imp[:8]))
    out["horizons"][str(h)] = rec
    (ROOT / "artifacts/predictability/multi_horizon_scan.json").write_text(json.dumps(out, indent=1))

print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
