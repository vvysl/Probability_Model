#!/usr/bin/env python3
"""Rare, strong-trend trades on many futures under the flat-22:45-00:00-Warsaw rule.

Cycle per Warsaw business day D: enter 00:30 Warsaw, exit 22:44 Warsaw (see
scripts/cycle_strategies.py). One round trip per held cycle (1 tick + fees,
"bbo" variant: measured spreads where available).

Trend state per market, from exit prices X (known before the cycle's entry):
  z_L   = (X_{D-1} - X_{D-1-L}) / (sigma_d * sqrt(L)), L in 20, 60, 120, 250,
          sigma_d = trailing 60-cycle std of exit-to-exit changes (points)
  align = all four signs agree
  zbar  = mean of the four z_L (strength)
Rules (trade the sign of zbar):
  all      : every day (baseline, = forced TSMOM blend)
  align    : only when all four horizons agree
  strong_q : only when |zbar| >= its q-quantile (q from design years per market)
  align+strong_q
Size: 10% annual vol target per market, cap 5x notional. Market filter
"cheap": daily cost / daily vol (median over design years) below CHEAP_MAX.
Portfolio = sum of per-market P&L / number of markets in the universe (so a
day with few positions has low risk, as in a real account).

Design 2012-2018 picks the rule; everything is shown on test 2019-end with a
20-day block bootstrap Sharpe CI, trades per year, hit rate and mean per trade.

Output: artifacts/predictability/trend_rare.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
WAW = ZoneInfo("Europe/Warsaw")
MARKETS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
LOOKBACKS = (20, 60, 120, 250)
TARGET = 0.10 / np.sqrt(252)
CAP = 5.0
SPLIT_YEAR = 2019
CHEAP_MAX = 0.02
QS = (0.5, 0.7, 0.85)
t0 = time.time()


def load(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    return pd.Series(c[0] + np.cumsum(np.clip(d, -lim, lim)), index=t + pd.Timedelta(minutes=1))


def asof(s: pd.Series, q: np.ndarray, tol_min: int) -> np.ndarray:
    ts = s.index.asi8
    i = np.searchsorted(ts, q, side="right") - 1
    ok = (i >= 0) & (q - ts[np.clip(i, 0, None)] <= tol_min * 60_000_000_000)
    out = np.full(len(q), np.nan)
    out[ok] = s.to_numpy()[i[ok]]
    return out


def local(days, hh, mm) -> np.ndarray:
    return pd.DatetimeIndex([pd.Timestamp(d.date(), tz=WAW) + pd.Timedelta(hours=hh, minutes=mm)
                             for d in days]).tz_convert("UTC").asi8


def sr(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * np.sqrt(252)) if len(x) > 20 and x.std() > 0 else float("nan")


def boot(x: np.ndarray, block: int = 20, n_boot: int = 3000) -> tuple[float, float]:
    rng = np.random.default_rng(0)
    n = len(x)
    nb = int(np.ceil(n / block))
    v = [sr(x[(rng.integers(0, n - block, nb)[:, None] + np.arange(block)).ravel()[:n]]) for _ in range(n_boot)]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def bbo_cost(root: str, tick: float, fee_ticks: float) -> float | None:
    p = ROOT / f"data/{root}_cut_quotes_warsaw.csv"
    if not p.exists():
        return None
    q = pd.read_csv(p)
    med = ((q["ask"] - q["bid"]) / 2).groupby(q["cut"]).median()  # median: limit-order-ish, robust to spikes
    return float(med.get("22:44", np.nan) + med.get("00:30", np.nan)) + fee_ticks * tick


days = pd.bdate_range("2012-01-02", "2026-11-11")
E_utc, X_utc = local(days, 0, 30), local(days, 22, 44)
C, X, PE, COSTA, COSTB = {}, {}, {}, {}, {}
for root, (tick, tv, fee) in MARKETS.items():
    s = load(root)
    pe, px = asof(s, E_utc, 10), asof(s, X_utc, 75)
    ok = np.isfinite(pe) & np.isfinite(px)
    C[root] = pd.Series(np.where(ok, px - pe, np.nan), index=days)
    X[root] = pd.Series(np.where(ok, px, np.nan), index=days)
    PE[root] = pd.Series(np.where(ok, pe, np.nan), index=days)
    COSTA[root] = tick * (1 + fee / tv)
    COSTB[root] = bbo_cost(root, tick, fee / tv)
    print(f"{root}: cycles {int(ok.sum()):,} [{time.time()-t0:.0f}s]", flush=True)

C, X, PE = pd.DataFrame(C), pd.DataFrame(X), pd.DataFrame(PE)
Xf = X.ffill()
sig_d = Xf.diff().where(X.notna()).rolling(60, min_periods=40).std().shift(1)  # points / cycle
vol_frac = sig_d / Xf.shift(1)
w_abs = (TARGET / vol_frac).clip(upper=CAP)
Z = {L: ((Xf - Xf.shift(L)) / (sig_d * np.sqrt(L))).shift(1) for L in LOOKBACKS}
zbar = sum(Z.values()) / len(LOOKBACKS)
align = sum(np.sign(z) for z in Z.values()).abs() == len(LOOKBACKS)
years = days.year.to_numpy()
design = pd.Series(years < SPLIT_YEAR, index=days)

# cost / daily-vol ratio per market (design median) -> "cheap" universe
ratio = {r: float((COSTA[r] / sig_d[r])[design].median()) for r in MARKETS}
cheap = [r for r in MARKETS if ratio[r] < CHEAP_MAX]
print("\ncost/daily-vol (design median): " + ", ".join(f"{r} {100*v:.1f}%" for r, v in ratio.items()))
print("cheap universe (<{:.0%}): {}".format(CHEAP_MAX, ", ".join(cheap)))

valid = C.notna() & zbar.notna() & w_abs.notna()
direction = np.sign(zbar)
abs_z = zbar.abs()
thr = {q: {r: float(abs_z[r][design & valid[r]].quantile(q)) for r in MARKETS} for q in QS}

rules = {"all": valid, "align": valid & align}
for q in QS:
    strong = pd.DataFrame({r: abs_z[r] >= thr[q][r] for r in MARKETS})
    rules[f"strong{int(q*100)}"] = valid & strong
    rules[f"align+strong{int(q*100)}"] = valid & align & strong


def run(mask: pd.DataFrame, universe: list[str], cost: dict) -> dict:
    w = (direction * w_abs).where(mask)[universe]
    cf = pd.Series({r: cost[r] for r in universe})
    pnl = w * C[universe] / PE[universe] - w.abs() * (cf / PE[universe])
    port = pnl.sum(axis=1, min_count=0) / len(universe)
    has = valid[universe].any(axis=1)
    port = port[has]
    yrs = port.index.year
    tr = mask[universe].sum(axis=1)[has]
    per_trade = (pnl / w.abs()).stack()  # return per unit notional per trade
    per_trade_t = per_trade[per_trade.index.get_level_values(0).year >= SPLIT_YEAR]
    out = {}
    for nm, m in (("design", yrs < SPLIT_YEAR), ("test", yrs >= SPLIT_YEAR)):
        x = port[m].to_numpy()
        lo, hi = boot(x) if nm == "test" else (float("nan"), float("nan"))
        out[nm] = {"sr": sr(x), "lo": lo, "hi": hi, "ann_ret": float(x.mean() * 252),
                   "ann_vol": float(x.std() * np.sqrt(252)), "trades_per_yr": float(tr[m].sum() / (m.sum() / 252))}
    out["test"]["hit"] = float((per_trade_t > 0).mean())
    out["test"]["bps_per_trade"] = float(per_trade_t.mean() * 1e4)
    out["test"]["per_market_sr"] = {r: sr((pnl[r][pnl.index.year >= SPLIT_YEAR]).fillna(0).to_numpy()) for r in universe}
    return out


res = {"ratio": ratio, "cheap": cheap, "rules": {}}
for uname, uni in (("all9", list(MARKETS)), ("cheap", cheap)):
    for cname in ("assumed", "bbo"):
        cost = {r: (COSTB[r] if (cname == "bbo" and COSTB[r]) else COSTA[r]) for r in MARKETS}
        print(f"\n### universe {uname} ({len(uni)}), cost {cname}")
        print(f"{'rule':16s} | {'design SR':>9s} {'tr/yr':>6s} | {'test SR':>7s} {'[95% CI]':>15s} {'ret%':>6s} {'vol%':>5s} "
              f"{'tr/yr':>6s} {'hit':>5s} {'bps/tr':>7s}")
        for rname, mask in rules.items():
            o = run(mask, uni, cost)
            res["rules"][f"{uname}:{cname}:{rname}"] = o
            d, t = o["design"], o["test"]
            print(f"{rname:16s} | {d['sr']:9.2f} {d['trades_per_yr']:6.0f} | {t['sr']:7.2f} [{t['lo']:+.2f},{t['hi']:+.2f}] "
                  f"{100*t['ann_ret']:6.2f} {100*t['ann_vol']:5.2f} {t['trades_per_yr']:6.0f} {t['hit']:5.2f} "
                  f"{t['bps_per_trade']:+7.2f}", flush=True)

# pre-registered pick: best design SR among rules on the cheap universe, assumed cost
cand = {k: v for k, v in res["rules"].items() if k.startswith("cheap:assumed:")}
pick = max(cand, key=lambda k: cand[k]["design"]["sr"])
res["pick"] = pick
p = cand[pick]
print(f"\nPICK (best design SR, cheap universe, assumed cost): {pick}  design SR {p['design']['sr']:.2f} -> "
      f"test SR {p['test']['sr']:.2f} [{p['test']['lo']:+.2f},{p['test']['hi']:+.2f}], {p['test']['trades_per_yr']:.0f} trades/yr")
print("  per-market test SR: " + ", ".join(f"{r} {v:+.2f}" for r, v in p["test"]["per_market_sr"].items()))
(ROOT / "artifacts/predictability/trend_rare.json").write_text(json.dumps(res, indent=1, default=float))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
