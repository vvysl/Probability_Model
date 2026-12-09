#!/usr/bin/env python3
"""Minute-scale cross-market lead-lag: do other markets' last minutes predict
this market's next minutes beyond its own history?

Window: last 3 years where all 9 markets trade (1m continuous closes, residual
roll jumps clipped as in multi_horizon_scan). Union minute calendar, prices
forward-filled; a row exists only when the target market printed that minute.

For each target market and horizon h in {5, 15} minutes, ridge regression on
vol-normalised lagged returns:
    own   : own returns over the last 1, 5, 15 minutes
    cross : own + every other market's last 1 and 5 minute returns
Train first 70% of time, test the rest. Forward return is measured from the
close of minute t+1 (one minute execution delay) to kill bid-ask bounce.
Reported: OOS R2 own vs cross, direction AUC, and the gross/net edge in ticks
of trading the top 10% |prediction| of the cross model.

Output: artifacts/predictability/leadlag_scan.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
MARKETS = {
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
START, END = pd.Timestamp("2023-08-01", tz="UTC"), pd.Timestamp("2026-07-31", tz="UTC")
HS = (5, 15)
t0 = time.time()


def minute(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = pd.Series(np.r_[0.0, np.diff(c)])
    mad = d.abs().rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    s = pd.Series(c[0] + np.cumsum(np.clip(d.to_numpy(), -lim, lim)), index=t)
    return s[(s.index >= START) & (s.index < END)]


P_own = pd.DataFrame({r: minute(r) for r in MARKETS}).sort_index()
active = P_own.notna()
P = P_own.ffill()
n = len(P)
print(f"minutes {n:,} [{time.time()-t0:.0f}s]", flush=True)

vol = pd.DataFrame({r: P_own[r].dropna().diff().ewm(span=1380, min_periods=500).std()
                    .reindex(P.index).ffill() for r in MARKETS})


def nret(r: str, L: int) -> np.ndarray:
    return ((P[r] - P[r].shift(L)) / (vol[r] * np.sqrt(L))).to_numpy()


R = {(r, L): nret(r, L) for r in MARKETS for L in (1, 5, 15)}
cut = int(n * 0.7)
idx = np.arange(n)
out: dict = {"window": [str(START), str(END)], "test_start": str(P.index[cut]), "markets": {}}
print(f"test from {P.index[cut]}")
print(f"{'mkt':4s} {'h':>3s} {'R2own':>7s} {'R2cross':>7s} {'AUCown':>7s} {'AUCx':>6s} | top10% cross: "
      f"{'gross':>6s} {'net':>6s} {'t':>5s}  cost(t)  top coefs")
for r, (tick, tv, fee) in MARKETS.items():
    cost = 1.0 + fee / tv
    own_cols = [R[(r, L)] for L in (1, 5, 15)]
    x_cols = [R[(m, L)] for m in MARKETS if m != r for L in (1, 5)]
    names = [f"{r}_{L}" for L in (1, 5, 15)] + [f"{m}_{L}" for m in MARKETS if m != r for L in (1, 5)]
    Xo, Xx = np.column_stack(own_cols), np.column_stack(own_cols + x_cols)
    act = active[r].to_numpy()
    out["markets"][r] = {}
    for h in HS:
        # from close of t+1 to close of t+1+h, both on this market's own bars
        fwd = (P[r].shift(-(1 + h)) - P[r].shift(-1)).to_numpy()
        end_ok = active[r].shift(-(1 + h), fill_value=False).to_numpy() & active[r].shift(-1, fill_value=False).to_numpy()
        y = fwd / (vol[r].to_numpy() * np.sqrt(h))
        ok = act & end_ok & np.isfinite(y) & np.isfinite(Xx).all(axis=1)
        tr, te = ok & (idx < cut - h - 1), ok & (idx >= cut)
        yc = np.clip(y, -5, 5)
        mo = Ridge(alpha=10.0).fit(Xo[tr], yc[tr])
        mx = Ridge(alpha=10.0).fit(Xx[tr], yc[tr])
        po, px = mo.predict(Xo[te]), mx.predict(Xx[te])
        yt = y[te]
        r2 = lambda p: 1 - np.mean((yt - p) ** 2) / np.mean((yt - yt.mean()) ** 2)  # noqa: E731
        nz = yt != 0
        auc_o, auc_x = roc_auc_score(yt[nz] > 0, po[nz]), roc_auc_score(yt[nz] > 0, px[nz])
        top = np.abs(px) >= np.quantile(np.abs(px), 0.9)
        g = np.sign(px[top]) * fwd[te][top] / tick
        n_eff = max(top.sum() / h, 1.0)
        t_net = (g.mean() - cost) / (g.std() / np.sqrt(n_eff))
        coefs = sorted(zip(names, mx.coef_), key=lambda t: -abs(t[1]))[:4]
        out["markets"][r][str(h)] = {"r2_own": float(r2(po)), "r2_cross": float(r2(px)), "auc_own": float(auc_o),
                                     "auc_cross": float(auc_x), "n_test": int(te.sum()),
                                     "top10_gross_ticks": float(g.mean()), "top10_net_ticks": float(g.mean() - cost),
                                     "top10_t_net": float(t_net), "cost_ticks": cost,
                                     "top_coefs": [[a, float(b)] for a, b in coefs]}
        print(f"{r:4s} {h:3d} {r2(po):+7.4f} {r2(px):+7.4f} {auc_o:7.4f} {auc_x:6.4f} | {g.mean():+6.2f} "
              f"{g.mean()-cost:+6.2f} {t_net:+5.1f}  {cost:.2f}   "
              + ", ".join(f"{a}:{b:+.3f}" for a, b in coefs), flush=True)
(ROOT / "artifacts/predictability/leadlag_scan.json").write_text(json.dumps(out, indent=1))
print(f"done [{(time.time()-t0)/60:.1f} min]")
