#!/usr/bin/env python3
"""Rich raw-candle encoding at long horizons: a model on the last K candles.

No indicators and no hand-made bins. Each bar is described by raw numbers
normalised by the trailing mean bar range (EWMA span 100, known before the bar):
  body, upper wick, lower wick, range, close location in range,
  gap from the previous bar's close, log volume vs the same-time-of-day norm.
The model sees these for the last K bars (lags 0..K-1) plus hour and weekday
and the market id, pooled over 9 futures (the sample grows with the markets).

Bars and targets:
  tf=60  min : h = 4, 16 bars   (4 h, 16 h)
  tf=240 min : h = 1, 3 bars    (4 h, 12 h)
  cycle      : the Warsaw day cycle 00:30 -> 22:44 (flat-window rule), h = 1
Entry = close of the first 1m bar after the signal bar ends (1 min delay);
intraday windows that touch 22:45-00:00 Warsaw or a data gap are dropped.
Target in units of the bar scale; P&L reported in ticks.

Model: LightGBM regressor, trained on 2012-2018 (purged by the horizon),
evaluated on 2019-end. Null: the same model trained on the target circularly
shifted within each market. Trading: on test, take the sign of the prediction
when |prediction in ticks| > round-trip cost, and separately the top 10%
|prediction|; compare with always-long over the same windows.

Output: artifacts/predictability/raw_seq_model.json
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
WAW = ZoneInfo("Europe/Warsaw")
SPECS = {
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
K = 10
SPLIT = pd.Timestamp("2019-01-01", tz="UTC")
FORBID = 22 * 60 + 45
SETUPS = (("60", 60, (4, 16)), ("240", 240, (1, 3)), ("cycle", None, (1,)))
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=500,
              subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=10.0,
              n_jobs=10, verbosity=-1, random_state=0)
NS = 60_000_000_000
t0 = time.time()


def load(root: str) -> pd.DataFrame:
    df = pd.read_csv(CACHE / f"{root}_1m.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time").reset_index(drop=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    df["p"] = c[0] + np.cumsum(np.clip(d, -lim, lim))
    return df


def bars_clock(df: pd.DataFrame, tf: int) -> pd.DataFrame:
    key = df["time"].dt.floor(f"{tf}min")
    b = df.groupby(key).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                            close=("close", "last"), volume=("volume", "sum"), n=("close", "size"))
    b = b[b["n"] >= 0.5 * tf].reset_index().rename(columns={"index": "time"})
    b["end"] = b["time"] + pd.Timedelta(minutes=tf)
    return b


def bars_cycle(df: pd.DataFrame) -> pd.DataFrame:
    loc = df["time"].dt.tz_convert(WAW)
    mod = (loc.dt.hour * 60 + loc.dt.minute).to_numpy()
    keep = (mod >= 30) & (mod < FORBID - 1)  # 00:30 .. 22:43 bars (exit at 22:44)
    d = df[keep]
    day = loc[keep].dt.tz_localize(None).dt.normalize()
    b = d.groupby(day.to_numpy()).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                      close=("close", "last"), volume=("volume", "sum"), n=("close", "size"))
    b = b[b["n"] >= 600].reset_index().rename(columns={"index": "day"})
    b["time"] = pd.DatetimeIndex([pd.Timestamp(x, tz=WAW) + pd.Timedelta(minutes=30) for x in b["day"]]).tz_convert("UTC")
    b["end"] = pd.DatetimeIndex([pd.Timestamp(x, tz=WAW) + pd.Timedelta(hours=22, minutes=44) for x in b["day"]]).tz_convert("UTC")
    return b.drop(columns="day")


def features(b: pd.DataFrame, root_id: int) -> pd.DataFrame:
    o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    rng = h - l
    scale = pd.Series(rng).ewm(span=100, min_periods=50).mean().shift(1).to_numpy()
    prev_c = np.r_[np.nan, c[:-1]]
    lv = np.log1p(v)
    mod = (b["time"].dt.hour * 60 + b["time"].dt.minute).to_numpy()
    base = pd.Series(lv).groupby(mod).transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1)).to_numpy()
    per = {
        "body": (c - o) / scale, "uw": (h - np.maximum(o, c)) / scale, "lw": (np.minimum(o, c) - l) / scale,
        "rng": rng / scale, "loc": np.where(rng > 0, (c - l) / np.where(rng > 0, rng, 1), 0.5),
        "gap": (o - prev_c) / scale, "vol": lv - base,
    }
    F = {}
    for j in range(K):
        for k, a in per.items():
            F[f"{k}_{j}"] = np.r_[np.full(j, np.nan), a[: len(a) - j]] if j else a
    F["hour"] = b["time"].dt.hour.to_numpy()
    F["dow"] = b["time"].dt.dayofweek.to_numpy()
    F["mkt"] = np.full(len(b), root_id)
    out = pd.DataFrame(F)
    out["scale"] = scale
    return out


def targets(df: pd.DataFrame, b: pd.DataFrame, tf: int | None, hs: tuple[int, ...], tick: float) -> dict:
    ts = df["time"].to_numpy("datetime64[ns]").astype(np.int64) + NS  # 1m bar end
    p = df["p"].to_numpy()
    end = b["end"].to_numpy("datetime64[ns]").astype(np.int64)
    out = {}
    if tf is None:  # cycle: signal at the end of cycle D, trade cycle D+1 (00:30 -> 22:44)
        st = b["time"].to_numpy("datetime64[ns]").astype(np.int64)
        e_t, x_t = np.r_[st[1:], 0], np.r_[end[1:], 0]
        ie = np.searchsorted(ts, e_t, side="right") - 1
        ix = np.searchsorted(ts, x_t, side="right") - 1
        ok = (ie >= 0) & (ix >= 0) & (e_t - ts[np.clip(ie, 0, None)] <= 10 * NS) & (x_t - ts[np.clip(ix, 0, None)] <= 75 * NS)
        ok &= np.r_[(st[1:] - end[:-1]) < 4 * 24 * 60 * NS, False]  # next cycle within 4 days
        f = np.full(len(b), np.nan)
        f[ok[:len(b)]] = (p[ix[ok]] - p[ie[ok]]) / tick
        out[1] = f
        return out
    entry = end + NS
    ie = np.searchsorted(ts, entry, side="right") - 1
    ok_e = (ie >= 0) & (entry - ts[np.clip(ie, 0, None)] <= NS)
    waw = pd.DatetimeIndex(entry.astype("datetime64[ns]"), tz="UTC").tz_convert(WAW)
    emod = (waw.hour * 60 + waw.minute).to_numpy()
    for h in hs:
        L = h * tf
        ex = entry + L * NS
        ix = np.searchsorted(ts, ex, side="right") - 1
        ok = ok_e & (ix >= 0) & (ex - ts[np.clip(ix, 0, None)] <= 2 * NS) & ((ix - ie) >= 0.85 * L * (1 if L < 600 else 0.9))
        ok &= ~((emod >= FORBID) | ((emod < FORBID) & (emod + L > FORBID)))  # window must end before 22:45 Warsaw
        f = np.full(len(b), np.nan)
        f[ok] = (p[ix[ok]] - p[ie[ok]]) / tick
        out[h] = f
    return out


# ------------------------------------------------------------------ build pooled datasets
data = {name: [] for name, _, _ in SETUPS}
for i, (root, (tick, tv, fee)) in enumerate(SPECS.items()):
    df = load(root)
    cost = 1 + fee / tv
    for name, tf, hs in SETUPS:
        b = bars_cycle(df) if tf is None else bars_clock(df, tf)
        F = features(b, i)
        T = targets(df, b, tf, hs, tick)
        F["time"] = b["time"].to_numpy()
        F["root"] = root
        F["cost"] = cost
        F["scale_ticks"] = F["scale"] / tick
        for h, y in T.items():
            F[f"y{h}"] = y
        data[name].append(F)
    print(f"{root} built [{time.time()-t0:.0f}s]", flush=True)

res: dict = {}
rng_g = np.random.default_rng(0)
for name, tf, hs in SETUPS:
    D = pd.concat(data[name], ignore_index=True)
    feat = [c for c in D.columns if c.split("_")[0] in ("body", "uw", "lw", "rng", "loc", "gap", "vol")] + ["hour", "dow", "mkt"]
    if tf is None:
        feat.remove("hour")
    Xa = D[feat].to_numpy(np.float32)
    tm = pd.to_datetime(D["time"], utc=True)
    is_tr = (tm < SPLIT).to_numpy()
    for h in hs:
        y = D[f"y{h}"].to_numpy()
        yn = y / D["scale_ticks"].to_numpy()  # in bar-scale units, comparable across markets
        purge = pd.Timedelta(minutes=(tf or 1440) * h)
        tr = is_tr & (tm < SPLIT - purge).to_numpy() & np.isfinite(yn) & np.isfinite(D["scale"].to_numpy())
        te = ~is_tr & np.isfinite(yn) & np.isfinite(D["scale"].to_numpy())
        # null target: circular shift inside each market
        yn_null = yn.copy()
        for r in SPECS:
            m = (D["root"] == r).to_numpy()
            yn_null[m] = np.roll(yn[m], int(rng_g.integers(m.sum() // 4, 3 * m.sum() // 4)))
        rec = {}
        for lab, target in (("real", yn), ("null", yn_null)):
            ok_tr = tr & np.isfinite(target)
            mdl = lgb.LGBMRegressor(**PARAMS).fit(Xa[ok_tr], np.clip(target[ok_tr], -5, 5))
            pred = mdl.predict(Xa[te])
            pt = pred * D["scale_ticks"].to_numpy()[te]  # predicted ticks
            yt = y[te]
            cost = D["cost"].to_numpy()[te]
            roots = D["root"].to_numpy()[te]
            per = {}
            for r in SPECS:
                m = roots == r
                if m.sum() < 200:
                    continue
                c_ = float(np.corrcoef(pred[m], yn[te][m])[0, 1])
                go = m & (np.abs(pt) > cost)
                top = m & (np.abs(pred) >= np.quantile(np.abs(pred[m]), 0.9))
                g1 = np.sign(pt[go]) * yt[go] - cost[go]
                g2 = np.sign(pt[top]) * yt[top] - cost[top]
                lo = yt[m] - cost[m]
                tt = lambda v: float(v.mean() / v.std() * np.sqrt(max(len(v) / h, 1))) if len(v) > 20 else float("nan")  # noqa: E731
                per[r] = {"corr": c_, "n_cost": int(go.sum()), "net_cost": float(g1.mean()) if len(g1) else float("nan"),
                          "t_cost": tt(g1), "n_top": int(top.sum()), "net_top": float(g2.mean()), "t_top": tt(g2),
                          "long_net": float(lo.mean()), "long_t": tt(lo)}
            rec[lab] = per
        res[f"{name}_h{h}"] = rec
        print(f"\n### bars {name}, h={h}  (train {tr.sum():,}, test {te.sum():,})  [{time.time()-t0:.0f}s]")
        print(f"{'mkt':4s} {'corr':>7s} {'null':>7s} | {'|pred|>cost: n':>14s} {'net t/tr':>8s} {'t':>6s} | "
              f"{'top10%: net':>11s} {'t':>6s} {'null':>7s} | {'long net':>8s} {'t':>6s}")
        for r, v in rec["real"].items():
            nl = rec["null"].get(r, {})
            print(f"{r:4s} {v['corr']:+7.4f} {nl.get('corr', np.nan):+7.4f} | {v['n_cost']:14d} {v['net_cost']:+8.2f} "
                  f"{v['t_cost']:+6.2f} | {v['net_top']:+11.2f} {v['t_top']:+6.2f} {nl.get('net_top', np.nan):+7.2f} | "
                  f"{v['long_net']:+8.2f} {v['long_t']:+6.2f}", flush=True)
    (ROOT / "artifacts/predictability/raw_seq_model.json").write_text(json.dumps(res, indent=1, default=float))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
