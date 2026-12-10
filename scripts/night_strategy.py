#!/usr/bin/env python3
"""Night-only long vs buy-and-hold on equity index futures.

Daily P&L in fraction of price, per contract, New York cuts (DST-aware):
  buyhold : D-1 16:00 -> D 16:00 (no daily trading cost)
  night16 : long D-1 16:00 -> D 09:30, flat in the day (1 round trip a day)
  night18 : long D-1 18:00 -> D 09:30 (skips the post-close segment)
  day     : long D 09:30 -> D 16:00 (reference)
Prices: last 1m close at or before the cut (5 min tolerance; 18:00 uses the
Globex reopen, 3 h tolerance). Days missing any cut are dropped for all
strategies so they share one calendar.

Costs per round trip: COST_TICKS (1 tick spread + fees) by default; the BBO
measured cost from data/{ROOT}_cut_quotes.csv is applied when that file exists
(see scripts/bbo_cut_quotes.py), and a 2x stress is shown.
Sharpe difference night - buyhold: 20-day moving-block bootstrap (5000 draws),
full sample and 2012-2018 / 2019-end; share of rolling 3-year windows where
night beats buy-and-hold.

Output: artifacts/predictability/night_strategy.json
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
NY = ZoneInfo("America/New_York")
MARKETS = {"NQ": (0.25, 5.0, 4.5), "RTY": (0.1, 5.0, 4.5), "ES": (0.25, 12.5, 4.5), "YM": (1.0, 5.0, 4.5)}
SPLIT_YEAR = 2019
t0 = time.time()


def load(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    return pd.Series(c[0] + np.cumsum(np.clip(d, -lim, lim)), index=t + pd.Timedelta(minutes=1))


def at(s: pd.Series, days, hh: int, mm: int, tol_min: int = 5) -> np.ndarray:
    q = pd.DatetimeIndex([pd.Timestamp(d.date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm)
                          for d in days]).tz_convert("UTC").asi8
    ts = s.index.asi8
    i = np.searchsorted(ts, q, side="right") - 1
    ok = (i >= 0) & (q - ts[np.clip(i, 0, None)] <= tol_min * 60_000_000_000)
    out = np.full(len(q), np.nan)
    out[ok] = s.to_numpy()[i[ok]]
    return out


def sr(x: np.ndarray) -> float:
    return float(x.mean() / x.std() * np.sqrt(252))


def boot_diff(a: np.ndarray, b: np.ndarray, block: int = 20, n_boot: int = 5000) -> dict:
    rng = np.random.default_rng(0)
    n = len(a)
    nb = int(np.ceil(n / block))
    d = np.empty(n_boot)
    for i in range(n_boot):
        ix = (rng.integers(0, n - block, nb)[:, None] + np.arange(block)).ravel()[:n]
        d[i] = sr(a[ix]) - sr(b[ix])
    return {"diff": sr(a) - sr(b), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)),
            "p_le_0": float((d <= 0).mean())}


def stats(x: pd.Series) -> dict:
    eq = x.cumsum()
    dd = float((eq - eq.cummax()).min())
    return {"sharpe": sr(x.to_numpy()), "ann_ret": float(x.mean() * 252), "ann_vol": float(x.std() * np.sqrt(252)),
            "max_dd": dd, "dd_in_vol": dd / float(x.std() * np.sqrt(252))}


out: dict = {}
for root, (tick, tv, fee) in MARKETS.items():
    s = load(root)
    loc = s.index.tz_convert(NY)
    days = pd.DatetimeIndex(sorted(set(loc[(loc.hour == 9) & (loc.minute == 31)].normalize().tz_localize(None))))
    days = days[days.dayofweek < 5]
    P = pd.DataFrame({"o": at(s, days, 9, 30), "c": at(s, days, 16, 0), "e": at(s, days, 18, 0, 180)}, index=days)
    P["c_prev"], P["e_prev"] = P["c"].shift(1), P["e"].shift(1)
    P = P.dropna()
    px = P["c_prev"]
    cost_assumed = tick + fee / tv * tick
    q_path = ROOT / f"data/{root}_cut_quotes.csv"
    cost_bbo = None
    if q_path.exists():
        q = pd.read_csv(q_path)
        half = (q["ask"] - q["bid"]) / 2
        hs = half.groupby(q["cut"]).mean()
        # buy at the 16:00 ask, sell at the 09:30 bid: pay half-spread at each
        cost_bbo = float(hs.get("16:00", np.nan) + hs.get("09:30", np.nan)) + fee / tv * tick
        cost_bbo18 = float(hs.get("18:00", np.nan) + hs.get("09:30", np.nan)) + fee / tv * tick
        print(f"{root} BBO mean half-spread (ticks): " + ", ".join(f"{k} {v/tick:.3f}" for k, v in hs.items()))
    R = {
        "buyhold": (P["c"] - P["c_prev"]) / px,
        "night16": (P["o"] - P["c_prev"]) / px,
        "night18": (P["o"] - P["e_prev"]) / px,
        "day": (P["c"] - P["o"]) / px,
    }
    costs = {"assumed": cost_assumed, "x2": 2 * cost_assumed}
    if cost_bbo is not None:
        costs["bbo"] = cost_bbo
    res = {"n_days": int(len(P)), "start": str(P.index[0].date()), "end": str(P.index[-1].date()),
           "cost_ticks": {k: v / tick for k, v in costs.items()}, "variants": {}}
    print(f"\n=== {root}  {P.index[0].date()} -> {P.index[-1].date()}  days {len(P):,}  "
          f"cost ticks: " + ", ".join(f"{k} {v/tick:.2f}" for k, v in costs.items()))
    bh = R["buyhold"]
    st = stats(bh)
    print(f"{'strategy':18s} {'Sharpe':>6s} {'ret%':>6s} {'vol%':>6s} {'DD/vol':>6s} | "
          f"{'SR diff vs BH [95% CI] p<=0':>36s} | {'<2019 diff p':>14s} {'>=2019 diff p':>14s} | 3y win%")
    print(f"{'buyhold':18s} {st['sharpe']:6.2f} {100*st['ann_ret']:6.2f} {100*st['ann_vol']:6.2f} {st['dd_in_vol']:6.2f} |")
    res["variants"]["buyhold"] = st
    early = bh.index.year < SPLIT_YEAR
    for strat in ("night16", "night18", "day"):
        for cname, c in costs.items():
            x = R[strat] - c / px
            stt = stats(x)
            b = boot_diff(x.to_numpy(), bh.to_numpy())
            be = boot_diff(x[early].to_numpy(), bh[early].to_numpy(), n_boot=2000)
            bl = boot_diff(x[~early].to_numpy(), bh[~early].to_numpy(), n_boot=2000)
            roll = pd.Series(x.to_numpy(), index=x.index).rolling(756)
            r_sr = roll.mean() / roll.std()
            r_bh = bh.rolling(756).mean() / bh.rolling(756).std()
            win = float(((r_sr - r_bh).dropna() > 0).mean())
            key = f"{strat}:{cname}"
            res["variants"][key] = {**stt, "boot": b, "boot_early": be, "boot_late": bl, "roll3y_win": win}
            print(f"{key:18s} {stt['sharpe']:6.2f} {100*stt['ann_ret']:6.2f} {100*stt['ann_vol']:6.2f} "
                  f"{stt['dd_in_vol']:6.2f} | {b['diff']:+6.2f} [{b['lo']:+.2f},{b['hi']:+.2f}] p={b['p_le_0']:.3f}      | "
                  f"{be['diff']:+.2f} p={be['p_le_0']:.2f}  {bl['diff']:+.2f} p={bl['p_le_0']:.2f} | {100*win:5.1f}",
                  flush=True)
            if strat == "day":
                break
    out[root] = res

(ROOT / "artifacts/predictability/night_strategy.json").write_text(json.dumps(out, indent=1))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
