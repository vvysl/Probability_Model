#!/usr/bin/env python3
"""Volatility targeting: does sizing a long position by forecast volatility
beat buy-and-hold, and does a better vol forecast beat the classic trailing one?

Daily bars from 1m continuous closes (residual roll jumps clipped at 40x the
trailing mean |1m change|). Trading day = UTC date of (time + 2h), so the CME
session that opens ~22:00-23:00 UTC belongs to the next day.
RV_d = sum of squared 1m changes inside the day (points^2).

Forecasts of next-day sigma (all strictly causal, fitted walk-forward: refit
every January on all earlier days, first out-of-sample year 2015):
  trail20 : sqrt(mean RV over the last 20 days)            (classic benchmark)
  ewma    : sqrt(EWMA(RV), span 20)
  har     : OLS log RV_{t+1} ~ log RV_d, log RV_w(5), log RV_m(22)
  gbm     : LightGBM on HAR terms + last-hour RV, |ret|, signed ret, weekday

Strategy (decided at the close of day t, held over day t+1):
  w_t = min(cap, target / sigma_hat_t),  target = median sigma_hat in the
  fit window, so the average leverage is ~1. cap = 2.
  Return = w_t * r_{t+1} - cost * |w_t - w_{t-1}|, r = close change / prev close,
  cost = (1 tick + fees) per unit notional turned over.
Metrics over 2015..end: Sharpe, ann. return/vol, max drawdown, Calmar,
turnover, stability of realised vol (std of rolling 63d vol). Sharpe
differences get a 20-day moving-block bootstrap (2000 draws).

Output: artifacts/predictability/vol_target.json (+ printed tables)
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
DAILY = ROOT / "artifacts/predictability/daily_rv_panel.pkl"
MARKETS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
FIRST_OOS = 2015
CAP = 2.0
EPS = 1e-12
t0 = time.time()


def daily(root: str) -> pd.DataFrame:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    d = np.clip(d, -lim, lim)
    p = c[0] + np.cumsum(d)
    day = (t + pd.Timedelta(hours=2)).dt.tz_localize(None).dt.normalize()
    g = pd.DataFrame({"day": day, "p": p, "d2": d * d, "t": t})
    last_hr = g["t"].groupby(g["day"]).transform("max") - g["t"] < pd.Timedelta(hours=1)
    g["d2h"] = np.where(last_hr, g["d2"], 0.0)
    out = g.groupby("day").agg(close=("p", "last"), rv=("d2", "sum"), rv_h=("d2h", "sum"), n=("p", "size"))
    out = out[out["n"] >= 120]  # drop stub/holiday sessions
    print(f"  {root}: {len(out):,} days", flush=True)
    return out


if DAILY.exists():
    panel = pd.read_pickle(DAILY)
else:
    print("building daily panel…", flush=True)
    panel = {r: daily(r) for r in MARKETS}
    pd.to_pickle(panel, DAILY)


def features(g: pd.DataFrame) -> pd.DataFrame:
    lrv = np.log(g["rv"] + EPS)
    f = pd.DataFrame(index=g.index)
    f["l_d"] = lrv
    f["l_w"] = np.log(g["rv"].rolling(5).mean() + EPS)
    f["l_m"] = np.log(g["rv"].rolling(22).mean() + EPS)
    f["l_h"] = np.log(g["rv_h"] + EPS)
    ret = g["close"].diff()
    f["absret"] = np.log(ret.abs() + EPS) - 0.5 * f["l_m"]
    f["sret"] = ret / np.sqrt(g["rv"].rolling(22).mean())
    f["dow"] = g.index.dayofweek
    return f


PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
              n_jobs=8, verbosity=-1, random_state=0)


def forecasts(g: pd.DataFrame, first_oos: int) -> pd.DataFrame:
    f = features(g)
    y = np.log(g["rv"].shift(-1) + EPS)  # next-day log RV (target only)
    S = pd.DataFrame(index=g.index)
    S["trail20"] = np.sqrt(g["rv"].rolling(20).mean())
    S["ewma"] = np.sqrt(g["rv"].ewm(span=20, min_periods=20).mean())
    S["har"] = np.nan
    S["gbm"] = np.nan
    har_cols = ["l_d", "l_w", "l_m"]
    years = sorted({d.year for d in g.index if d.year >= first_oos})
    for yr in years:
        tr = (g.index.year < yr) & f[har_cols].notna().all(axis=1) & y.notna() & (f["l_d"] > -25)
        te = (g.index.year == yr) & f[har_cols].notna().all(axis=1)
        if tr.sum() < 500 or te.sum() == 0:
            continue
        # tr rows use y(t)=RV(t+1); last train row's target is the first day of yr -> drop it (purge 1)
        tr_idx = np.flatnonzero(tr)[:-1]
        A = np.c_[np.ones(len(tr_idx)), f[har_cols].to_numpy()[tr_idx]]
        beta, *_ = np.linalg.lstsq(A, y.to_numpy()[tr_idx], rcond=None)
        resid_var = np.var(y.to_numpy()[tr_idx] - A @ beta)
        At = np.c_[np.ones(te.sum()), f[har_cols].to_numpy()[te]]
        # E[RV] under lognormal error: exp(mu + var/2)
        S.loc[te, "har"] = np.sqrt(np.exp(At @ beta + resid_var / 2))
        cols = list(f.columns)
        m = lgb.LGBMRegressor(**PARAMS).fit(f[cols].to_numpy()[tr_idx], y.to_numpy()[tr_idx])
        pr_tr = m.predict(f[cols].to_numpy()[tr_idx])
        rv_g = np.var(y.to_numpy()[tr_idx] - pr_tr)
        S.loc[te, "gbm"] = np.sqrt(np.exp(m.predict(f[cols].to_numpy()[te]) + rv_g / 2))
    S["y"] = y
    return S


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    eq = r.cumsum()
    dd = (eq - eq.cummax()).min()
    ann_r, ann_v = r.mean() * 252, r.std() * np.sqrt(252)
    rv63 = r.rolling(63).std() * np.sqrt(252)
    return {"sharpe": ann_r / ann_v, "ann_ret": ann_r, "ann_vol": ann_v, "max_dd": dd,
            "calmar": ann_r / abs(dd) if dd < 0 else np.nan, "dd_in_vol": dd / ann_v, "vol_of_vol": float(rv63.std()),
            "worst_day": r.min(), "n": len(r)}


def block_boot_sharpe_diff(a: np.ndarray, b: np.ndarray, block: int = 20, n_boot: int = 2000) -> tuple:
    rng = np.random.default_rng(0)
    n = len(a)
    nb = int(np.ceil(n / block))
    sr = lambda x: x.mean() / x.std() * np.sqrt(252)  # noqa: E731
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.integers(0, n - block, nb)
        ix = (st[:, None] + np.arange(block)).ravel()[:n]
        diffs[i] = sr(a[ix]) - sr(b[ix])
    d0 = sr(a) - sr(b)
    return float(d0), float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975)), float((diffs <= 0).mean())


out: dict = {}
for root, (tick, tv, fee) in MARKETS.items():
    g = panel[root]
    first_oos = max(FIRST_OOS, g.index[0].year + 3)  # >= ~3 years of fit data (RTY starts 2017)
    S = forecasts(g, first_oos)
    oos = S.index.year >= first_oos
    # forecast accuracy (log RV, R2)
    yy = S["y"][oos]
    acc = {}
    for k in ("trail20", "ewma", "har", "gbm"):
        lp = np.log(S[k][oos] ** 2 + EPS)
        ok = yy.notna() & lp.notna() & (yy > -25)
        e = yy[ok] - lp[ok]
        acc[k] = float(1 - np.mean((e - e.mean()) ** 2) / np.var(yy[ok]))  # R2 after bias removal
    r_next = (g["close"].shift(-1) - g["close"]) / g["close"]
    cost_unit = (tick + fee / tv * tick) / g["close"]  # 1 tick + fees, per 1.0 notional turned
    strat = {"buyhold": pd.Series(1.0, index=g.index)}
    for k in ("trail20", "ewma", "har", "gbm"):
        sig = S[k]
        # target: median forecast over the years before FIRST_OOS for trail20/ewma; for model
        # forecasts the first fitted year's median is used (no look-ahead beyond that year).
        ref = sig[(S.index.year < first_oos)].median()
        if not np.isfinite(ref):
            ref = sig[S.index.year == first_oos].median()
        w = (ref / sig).clip(upper=CAP)
        strat[k] = w
    rets, res = {}, {}
    for k, w in strat.items():
        w = w.where(oos)
        pnl = w * r_next - cost_unit * w.diff().abs().fillna(0)
        pnl = pnl[oos].dropna()
        rets[k] = pnl
        s = stats(pnl)
        s["turnover_per_yr"] = float(w[oos].diff().abs().sum() / (oos.sum() / 252))
        s["avg_lev"] = float(w[oos].mean())
        res[k] = s
    common = pd.concat(rets, axis=1).dropna()
    boot = {}
    for a_, b_ in (("gbm", "buyhold"), ("har", "buyhold"), ("trail20", "buyhold"),
                   ("gbm", "trail20"), ("har", "trail20"), ("gbm", "har")):
        boot[f"{a_}-{b_}"] = block_boot_sharpe_diff(common[a_].to_numpy(), common[b_].to_numpy())
    out[root] = {"forecast_r2": acc, "strategies": res, "sharpe_diff_boot": boot,
                 "oos": [str(common.index[0].date()), str(common.index[-1].date())]}
    print(f"\n=== {root}  OOS {common.index[0].date()} -> {common.index[-1].date()}   "
          f"forecast R2 logRV: " + "  ".join(f"{k} {v:.3f}" for k, v in acc.items()))
    print(f"{'':9s} {'Sharpe':>7s} {'ret%':>6s} {'vol%':>6s} {'maxDD%':>7s} {'Calmar':>6s} {'volvol':>6s} "
          f"{'worst%':>7s} {'lev':>5s} {'turn/yr':>7s} {'DD/vol':>6s}")
    for k, s in res.items():
        print(f"{k:9s} {s['sharpe']:7.3f} {100*s['ann_ret']:6.2f} {100*s['ann_vol']:6.2f} {100*s['max_dd']:7.1f} "
              f"{s['calmar']:6.2f} {100*s['vol_of_vol']:6.2f} {100*s['worst_day']:7.2f} {s['avg_lev']:5.2f} "
              f"{s['turnover_per_yr']:7.1f} {s['dd_in_vol']:6.2f}")
    print("Sharpe diff [95% CI] p(<=0): " + " | ".join(f"{k} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}] {v[3]:.2f}"
                                                     for k, v in boot.items()), flush=True)

(ROOT / "artifacts/predictability/vol_target.json").write_text(json.dumps(out, indent=1, default=float))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
