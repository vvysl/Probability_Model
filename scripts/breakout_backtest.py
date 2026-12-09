#!/usr/bin/env python3
"""Volatility breakout backtest on ES 1-second BBO (val -> test protocol).

Signals: data/ES_vol_signals.csv (scripts/vol_signals.py) — out-of-sample sigma
forecasts for val (2025-09-30..2025-12-15) and test (2025-12-15..2026-07-30).
Simulator: pm.breakout (OCO stop bracket, bid/ask fills, stop, time exit).

Grid: h in {15,60}, k (d = k*sigma) in {0.25,0.5,1.0}, stop s in {0.5,1.0,none},
vol filter: take a decision only if sigma >= val-quantile q, q in {0,0.5,0.8,0.9}.
Config chosen on VAL only (t-stat, >=100 trades), then reported on TEST, with a
random-timing control (same pass rate, 20 seeds) and extra-slippage sensitivity.

Needs `databento` to read .dbn.zst — run with a venv that has it:
    <python-with-databento> scripts/breakout_backtest.py
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.breakout import run_sequential, summarize  # noqa: E402
from pm.instruments import spec  # noqa: E402

BBO_DIR = Path(os.environ.get(
    "BBO_DIR", "/Users/vvvvysl/Desktop/Quanqora/research/data/databento_l2/bbo-1s"))
ap = argparse.ArgumentParser()
ap.add_argument("--root", default="ES")
args = ap.parse_args()
SYM = args.root
SP = spec(SYM)
FEE = SP["fee_rt"]          # commission+exchange, points per round trip (assumption)
EXTRA_SLIP = SP["slip_tick"]  # sensitivity: one extra tick per round trip
PV = SP["point_value"]
OUT = ROOT / "artifacts/predictability"
KS = (0.25, 0.5, 1.0)
STOPS = (0.5, 1.0, None)
QS = (0.0, 0.5, 0.8, 0.9)

t0 = time.time()
sig = pd.read_csv(ROOT / f"data/{SYM}_vol_signals.csv", parse_dates=["time", "decision_time"])
start = sig["decision_time"].min() - pd.Timedelta(days=1)
end = sig["decision_time"].max() + pd.Timedelta(days=1)

files = []
for p in sorted(BBO_DIR.glob(f"{SYM}_*.dbn.zst")):
    m = re.match(rf"^{SYM}_(\d{{8}})_(\d{{8}})", p.name)
    if not m:
        continue
    a = pd.Timestamp(m.group(1), tz="UTC")
    b = pd.Timestamp(m.group(2), tz="UTC") + pd.Timedelta(days=1)
    if b >= start and a <= end:
        files.append(p)
parts = []
for f in files:
    df = db.DBNStore.from_file(f).to_df()
    df = df[df["bid_px_00"].notna() & df["ask_px_00"].notna()]
    df = df[(df["bid_px_00"] > 0) & (df["ask_px_00"] >= df["bid_px_00"])]
    parts.append(pd.DataFrame({
        "ts": pd.DatetimeIndex(df.index).as_unit("ns").asi8, "bid": df["bid_px_00"].to_numpy(float),
        "ask": df["ask_px_00"].to_numpy(float), "inst": df["instrument_id"].to_numpy(np.int64)}))
    print(f"{f.name}: {len(df):,}", flush=True)
Q = pd.concat(parts, ignore_index=True).sort_values("ts", kind="stable")
Q = Q.drop_duplicates("ts", keep="last")
ts, bid, ask, inst = (Q[c].to_numpy() for c in ("ts", "bid", "ask", "inst"))
print(f"quotes {len(Q):,} loaded [{time.time()-t0:.0f}s]", flush=True)


def run(sub: pd.DataFrame, h: int, k: float, s, take: np.ndarray, fee: float = FEE):
    dt = sub["decision_time"]
    dt = dt.dt.tz_convert("UTC") if dt.dt.tz is not None else dt.dt.tz_localize("UTC")
    dec = dt.dt.as_unit("ns").astype("int64").to_numpy()  # pandas 3 may parse as [us]
    return run_sequential(ts, bid, ask, inst, dec, k * sub["sigma_pts"].to_numpy(float), take, h, s, fee)


rows = []
for h in sorted(sig["h"].unique()):
    val = sig[(sig.h == h) & (sig.split == "val")].sort_values("decision_time")
    test = sig[(sig.h == h) & (sig.split == "test")].sort_values("decision_time")
    for k, s, q in itertools.product(KS, STOPS, QS):
        thr = float(np.quantile(val["sigma_pts"], q)) if q > 0 else -np.inf
        rec = {"h": int(h), "k": k, "stop": s if s is not None else "none", "q": q, "thr_sigma": thr}
        for name, sub in (("val", val), ("test", test)):
            tr = run(sub, h, k, s, sub["sigma_pts"].to_numpy() >= thr)
            sm = summarize(tr, PV)
            rec.update({f"{name}_{key}": v for key, v in sm.items()})
        rows.append(rec)
    print(f"h={h} grid done [{time.time()-t0:.0f}s]", flush=True)

G = pd.DataFrame(rows)
G.to_csv(OUT / f"breakout_{SYM}_grid.csv", index=False)
cols = ["h", "k", "stop", "q", "val_n_trades", "val_hit", "val_mean_pts", "val_t_stat",
        "test_n_trades", "test_hit", "test_mean_pts", "test_t_stat", "test_total_pts", "test_max_dd_pts"]
pd.set_option("display.width", 200)
print("\n=== all configs (sorted by VAL t-stat) ===")
print(G.sort_values("val_t_stat", ascending=False)[cols].round(3).to_string(index=False))

# chosen on VAL only
cand = G[G["val_n_trades"] >= 100].sort_values("val_t_stat", ascending=False)
best = cand.iloc[0]
print("\n=== chosen on VAL:", dict(best[["h", "k", "stop", "q"]]))
h, k, q = int(best.h), float(best.k), float(best.q)
s = None if best.stop == "none" else float(best.stop)
val = sig[(sig.h == h) & (sig.split == "val")].sort_values("decision_time")
test = sig[(sig.h == h) & (sig.split == "test")].sort_values("decision_time")
thr = float(best.thr_sigma)
take = test["sigma_pts"].to_numpy() >= thr
tr = run(test, h, k, s, take)
sm = summarize(tr, PV)
sm_slip = summarize(tr.assign(pnl=tr["pnl"] - EXTRA_SLIP), PV) if len(tr) else {}
print("TEST:", {k_: round(v, 4) if isinstance(v, float) else v for k_, v in sm.items()})
print(f"TEST with +{EXTRA_SLIP} pt slippage: mean={sm_slip.get('mean_pts', float('nan')):.4f} "
      f"total={sm_slip.get('total_pts', float('nan')):.1f}")

# random-timing control: same pass rate, same k/s/h
rate = take.mean()
rng = np.random.default_rng(0)
ctrl = []
for _ in range(20):
    rt = run(test, h, k, s, rng.random(len(test)) < rate)
    ctrl.append(summarize(rt).get("mean_pts", np.nan))
ctrl = np.array(ctrl)
print(f"random-timing control (20 seeds): mean_pts {np.nanmean(ctrl):+.4f} "
      f"[{np.nanmin(ctrl):+.4f}, {np.nanmax(ctrl):+.4f}]  vs filtered {sm.get('mean_pts', float('nan')):+.4f}")

out = {"chosen": {k_: (v.item() if hasattr(v, "item") else v) for k_, v in best.items()},
       "test": sm, "test_extra_slip": sm_slip, "random_control_mean_pts": ctrl.tolist(),
       "root": SYM, "fee_pts": FEE, "extra_slip_pts": EXTRA_SLIP, "point_value": PV}
(OUT / f"breakout_{SYM}_result.json").write_text(json.dumps(out, indent=1, default=str))
tr.to_csv(OUT / f"breakout_{SYM}_test_trades.csv", index=False)
print(f"done [{(time.time()-t0)/60:.1f} min]")
