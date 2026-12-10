#!/usr/bin/env python3
"""Robustness of the 4h raw-candle signal (raw_seq_model.py, bars 240, h=1).

Checks on the 2019-end test period:
  1. seeds x parameter sets: top-10% |pred| net ticks and t per market
  2. causal threshold: top 10% of |pred| relative to the previous 500 test
     predictions of the same market (the first run used the whole-test quantile)
  3. per-year net for ES, NQ, YM, RTY (causal threshold, base params)
  4. ES signals executed on YM (same 4h bars): is the YM failure about YM's own
     predictions or about the market?
  5. simple rules on the last bar (thresholds from 2012-2018): after a wide bar
     (range >= q90), trade with / against its body, or toward its longer wick;
     both periods, net of cost.
Output: artifacts/predictability/seq240_robust.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ns = {"__file__": str(ROOT / "scripts/raw_seq_model.py")}
exec((ROOT / "scripts/raw_seq_model.py").read_text().split(
    "# ------------------------------------------------------------------ build pooled datasets")[0], ns)
load, bars_clock, features, targets, SPECS, PARAMS, SPLIT = (
    ns[k] for k in ("load", "bars_clock", "features", "targets", "SPECS", "PARAMS", "SPLIT"))
IDX = ("ES", "NQ", "YM", "RTY")
t0 = time.time()

parts = []
for i, (root, (tick, tv, fee)) in enumerate(SPECS.items()):
    df = load(root)
    b = bars_clock(df, 240)
    F = features(b, i)
    T = targets(df, b, 240, (1,), tick)
    F["time"] = b["time"].to_numpy()
    F["root"], F["cost"], F["tick"] = root, 1 + fee / tv, tick
    F["scale_ticks"] = F["scale"] / tick
    F["y1"] = T[1]
    parts.append(F)
    print(f"{root} [{time.time()-t0:.0f}s]", flush=True)
D = pd.concat(parts, ignore_index=True)
feat = [c for c in D.columns if c.split("_")[0] in ("body", "uw", "lw", "rng", "loc", "gap", "vol")] + ["hour", "dow", "mkt"]
tm = pd.to_datetime(D["time"], utc=True)
yn = D["y1"] / D["scale_ticks"]
ok = np.isfinite(yn) & np.isfinite(D["scale"])
tr = (ok & (tm < SPLIT - pd.Timedelta(hours=4))).to_numpy()
te = (ok & (tm >= SPLIT)).to_numpy()
Xtr, ytr = D.loc[tr, feat].to_numpy(np.float32), np.clip(yn[tr].to_numpy(), -5, 5)
Xte = D.loc[te, feat].to_numpy(np.float32)
T = D[te].reset_index(drop=True)
T["year"] = pd.to_datetime(T["time"], utc=True).dt.year


def tt(v: np.ndarray) -> float:
    return float(v.mean() / v.std() * np.sqrt(len(v))) if len(v) > 20 and v.std() > 0 else float("nan")


def top_mask(g: pd.DataFrame, causal: bool) -> np.ndarray:
    a = np.abs(g["pred"].to_numpy())
    if not causal:
        return a >= np.quantile(a, 0.9)
    thr = pd.Series(a).rolling(500, min_periods=200).quantile(0.9).shift(1).to_numpy()
    return np.isfinite(thr) & (a >= thr)


def evaluate(pred: np.ndarray, causal: bool) -> dict:
    T["pred"] = pred
    out = {}
    for r in SPECS:
        g = T[T.root == r]
        m = top_mask(g, causal)
        net = (np.sign(g["pred"].to_numpy()[m]) * g["y1"].to_numpy()[m] - g["cost"].to_numpy()[m])
        out[r] = (float(net.mean()), tt(net), int(m.sum()))
    return out


res: dict = {}
# 1-2. seeds x params, whole-test vs causal threshold
VARIANTS = {"base": {}, "shallow": dict(num_leaves=15, min_child_samples=2000),
            "deep": dict(num_leaves=63, min_child_samples=200, n_estimators=600)}
preds = {}
print(f"\n{'variant':14s} {'thr':6s} | " + " | ".join(f"{r:>13s}" for r in SPECS))
for vname, extra in VARIANTS.items():
    for seed in (0, 1, 2):
        p = dict(PARAMS, **extra, random_state=seed)
        mdl = lgb.LGBMRegressor(**p).fit(Xtr, ytr)
        pr = mdl.predict(Xte)
        preds[(vname, seed)] = pr
        for causal in (False, True):
            e = evaluate(pr, causal)
            res[f"{vname}_s{seed}_{'causal' if causal else 'whole'}"] = e
            print(f"{vname+' s'+str(seed):14s} {'causal' if causal else 'whole':6s} | "
                  + " | ".join(f"{e[r][0]:+7.2f} t{e[r][1]:+5.2f}" for r in SPECS), flush=True)

# ensemble of all 9 models, causal threshold -> used for the rest
ens = np.mean(list(preds.values()), axis=0)
e = evaluate(ens, True)
res["ensemble_causal"] = e
print("ensemble causal | " + " | ".join(f"{e[r][0]:+7.2f} t{e[r][1]:+5.2f}" for r in SPECS))

# 3. per year (ensemble, causal)
T["pred"] = ens
print("\nper year, ensemble, causal top 10% (net ticks/trade, n):")
yr = {}
for r in IDX:
    g = T[T.root == r].copy()
    g["sel"] = top_mask(g, True)
    g["net"] = np.sign(g["pred"]) * g["y1"] - g["cost"]
    s = g[g.sel].groupby("year")["net"].agg(["mean", "size"])
    yr[r] = {int(k): [float(v["mean"]), int(v["size"])] for k, v in s.iterrows()}
    print(f"  {r}: " + ", ".join(f"{k}:{v['mean']:+.1f}({int(v['size'])})" for k, v in s.iterrows()))
res["per_year"] = yr

# 4. ES signals on YM (same bar start times)
g_es = T[T.root == "ES"].copy()
g_es["sel"] = top_mask(g_es, True)
sig = g_es[g_es.sel].set_index("time")["pred"].apply(np.sign)
print("\ncross-execution (signals of row market on column market, net ticks/trade, t):")
cross = {}
for src in IDX:
    g_s = T[T.root == src].copy()
    g_s["sel"] = top_mask(g_s, True)
    s = g_s[g_s.sel].set_index("time")["pred"].apply(np.sign)
    row = {}
    for dst in IDX:
        g_d = T[T.root == dst].set_index("time")
        j = g_d.join(s.rename("s"), how="inner")
        net = (j["s"] * j["y1"] - j["cost"]).to_numpy()
        row[dst] = (float(net.mean()), tt(net), len(net))
    cross[src] = row
    print(f"  {src:4s} -> " + " | ".join(f"{d}: {row[d][0]:+7.2f} t{row[d][1]:+5.2f}" for d in IDX))
res["cross"] = cross
# agreement of selected-bar signs between ES and YM
g_ym = T[T.root == "YM"].set_index("time")
both = g_es.set_index("time")[["pred"]].join(g_ym[["pred"]], rsuffix="_ym", how="inner")
print(f"  sign agreement ES vs YM predictions on all common bars: {(np.sign(both.pred) == np.sign(both.pred_ym)).mean():.2f}")

# 5. simple rules on the last bar
print("\nsimple rules after a wide 4h bar (range_0 >= design q90), net ticks/trade (t):")
rules = {}
for r in IDX:
    g = D[(D.root == r) & ok].copy()
    des = pd.to_datetime(g["time"], utc=True) < SPLIT
    q = g.loc[des, "rng_0"].quantile(0.9)
    wide = g["rng_0"] >= q
    cand = {"with_body": np.sign(g["body_0"]), "against_body": -np.sign(g["body_0"]),
            "toward_long_wick": np.sign(g["uw_0"] - g["lw_0"]), "away_long_wick": -np.sign(g["uw_0"] - g["lw_0"])}
    rr = {}
    for nm, s in cand.items():
        m = wide & (s != 0)
        net = s[m] * g.loc[m, "y1"] - g.loc[m, "cost"]
        d, t_ = net[des[m]].to_numpy(), net[~des[m]].to_numpy()
        rr[nm] = {"design": (float(d.mean()), tt(d)), "test": (float(t_.mean()), tt(t_))}
    rules[r] = rr
    print(f"  {r}: " + " | ".join(f"{k}: {v['design'][0]:+.1f}(t{v['design'][1]:+.1f}) -> {v['test'][0]:+.1f}(t{v['test'][1]:+.1f})"
                                 for k, v in rr.items()))
res["simple_rules"] = rules
(ROOT / "artifacts/predictability/seq240_robust.json").write_text(json.dumps(res, indent=1, default=float))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
