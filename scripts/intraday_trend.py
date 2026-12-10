#!/usr/bin/env python3
"""Intraday momentum / trend following inside the US cash session only.

Constraint: no position outside the market's day session (New York time):
equity indices 09:30-16:00, CL 09:00-14:30, GC 08:20-13:30, ZN and 6E
08:20-15:00. Every trade opens after the session open and is closed by its end.

Grid: price at every minute open..close per trading day = last
1m close at or before that minute (residual roll jumps clipped as in the other
scans). Half days / missing opens are dropped. A signal computed at minute m
is executed at minute m+1 (one minute delay).

Strategies (one trade per day at most):
  A  gao:   sign(first-window return) -> hold the last window to the close.
            first window: prev close -> open+30m ("onfirst") or open -> open+30m
            ("first"); last window: the last 30 or 60 minutes.
  B  tsmom: at open+d minutes, sign(P[d] - P[open]) -> hold d+1 -> close,
            optionally only if |move| >= z * trailing 20d std of that move.
  C  orb:   opening range of N minutes; first close above the high (below the
            low) -> long (short) next minute; stop when a close crosses the
            other side (exit next minute) or "none"; exit at the close.
  D  dtrend: sign of the L-day close-to-close trend (known before the open)
            -> hold the session open+1m -> close.
Costs per round trip: COST_TICKS = 1 tick spread + fees (x2 stress shown).
Protocol: rank variants by t-stat on 2012-2018 (design), report all on
2019-end (test); the best design variant per family is the pre-registered
pick. Daily Sharpe uses all days (0 on no-trade days), P&L / price.

Usage: python scripts/intraday_trend.py [--markets ES,NQ,YM,RTY] [--tag idx]
Output: artifacts/predictability/intraday_trend_{tag}.json (+ csv of all variants)
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
NY = ZoneInfo("America/New_York")
# tick, USD per tick, fees per round trip (USD), session open, session close (NY)
SPECS = {
    "ES": (0.25, 12.5, 4.5, "09:30", "16:00"), "NQ": (0.25, 5.0, 4.5, "09:30", "16:00"),
    "YM": (1.0, 5.0, 4.5, "09:30", "16:00"), "RTY": (0.1, 5.0, 4.5, "09:30", "16:00"),
    "CL": (0.01, 10.0, 4.5, "09:00", "14:30"), "GC": (0.1, 10.0, 4.5, "08:20", "13:30"),
    "ZN": (1 / 64, 15.625, 3.5, "08:20", "15:00"), "6E": (0.00005, 6.25, 4.5, "08:20", "15:00"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--markets", default="ES,NQ,YM,RTY")
ap.add_argument("--tag", default="idx")
args = ap.parse_args()
MARKETS = {m: SPECS[m] for m in args.markets.split(",")}
SPLIT_YEAR = 2019
t0 = time.time()


def hm(x: str) -> int:
    h, m = x.split(":")
    return int(h) * 60 + int(m)


def grid(root: str, OPEN_MIN: int, CLOSE_MIN: int) -> tuple[pd.DatetimeIndex, np.ndarray, np.ndarray]:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True) + pd.Timedelta(minutes=1)  # close known at bar end
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    p = c[0] + np.cumsum(np.clip(d, -lim, lim))
    loc = t.dt.tz_convert(NY)
    mod = (loc.dt.hour * 60 + loc.dt.minute).to_numpy()
    day = loc.dt.tz_localize(None).dt.normalize().to_numpy()
    full = pd.DataFrame({"day": day, "mod": mod, "p": p})
    # also need the price at/just before the open -> include a 10-min lead-in, ffill
    m = (mod >= OPEN_MIN - 10) & (mod <= CLOSE_MIN)
    g = full[m].pivot_table(index="day", columns="mod", values="p", aggfunc="last")
    g = g.reindex(columns=range(OPEN_MIN - 10, CLOSE_MIN + 1)).ffill(axis=1, limit=5)
    G = g.loc[:, OPEN_MIN:CLOSE_MIN].to_numpy()
    # exact bars at the open and the close must exist (drops half days / gaps)
    ok = np.isfinite(G[:, 0]) & np.isfinite(G[:, -1]) & np.isfinite(G).mean(axis=1).__ge__(0.98)
    days = pd.DatetimeIndex(g.index)[ok]
    G = G[ok]
    G = pd.DataFrame(G).ffill(axis=1).to_numpy()
    days_ok = days.dayofweek < 5
    days, G = days[days_ok], G[days_ok]
    prev_close = np.r_[np.nan, G[:-1, -1]]
    return days, G, prev_close


def tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 5 and x.std() > 0 else float("nan")


def summarize(pnl_pts: np.ndarray, traded: np.ndarray, price: np.ndarray, years: np.ndarray, tick: float) -> dict:
    out = {}
    for name, m in (("all", np.ones(len(years), bool)), ("early", years < SPLIT_YEAR), ("late", years >= SPLIT_YEAR)):
        tr = traded & m
        x = pnl_pts[tr] / tick
        daily = np.where(traded, pnl_pts, 0.0)[m] / price[m]
        out[name] = {"n": int(tr.sum()), "mean_ticks": float(x.mean()) if len(x) else float("nan"),
                     "hit": float((x > 0).mean()) if len(x) else float("nan"), "t": tstat(x),
                     "sharpe": float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else float("nan")}
    return out


rows = []
for root, (tick, tv, fee, o_s, c_s) in MARKETS.items():
    days, G, pc = grid(root, hm(o_s), hm(c_s))
    NCOL = G.shape[1]
    years = days.year.to_numpy()
    price = G[:, 0]
    cost = tick + fee / tv * tick
    nd = len(days)
    print(f"\n=== {root} {o_s}-{c_s}: {nd:,} sessions {days[0].date()} -> {days[-1].date()}  cost {cost/tick:.2f} ticks "
          f"[{time.time()-t0:.0f}s]", flush=True)

    def add(family: str, params: dict, gross: np.ndarray, traded: np.ndarray) -> None:
        for cname, c in (("1x", cost), ("2x", 2 * cost)):
            net = gross - c
            s = summarize(net, traded & np.isfinite(gross), price, years, tick)
            rows.append({"market": root, "family": family, **params, "cost": cname,
                         **{f"{m}_{k}": v for k, d in s.items() for m, v in d.items()}})

    # ---- A: Gao et al. intraday momentum
    for sig_name, last in itertools.product(("onfirst", "first"), (30, 60)):
        base = pc if sig_name == "onfirst" else G[:, 0]
        sig = np.sign(G[:, 30] - base)
        e = NCOL - 1 - last
        gross = sig * (G[:, -1] - G[:, e])  # decision known at open+30m, entry at the window start
        add("gao", {"p1": sig_name, "p2": f"last{last}"}, gross, sig != 0)

    # ---- B: open-to-decision trend, hold to close
    offs = [o for o in (30, 60, 90, 150, 210, 270, 330) if o < NCOL - 16]
    for d, z in itertools.product(offs, (0.0, 0.5, 1.0)):
        mv = G[:, d] - G[:, 0]
        sd = pd.Series(mv).rolling(20, min_periods=15).std().shift(1).to_numpy()
        sig = np.sign(mv) * (np.abs(mv) >= z * sd)
        gross = sig * (G[:, -1] - G[:, d + 1])
        add("tsmom", {"p1": f"+{d}m", "p2": f"z{z}"}, gross, (sig != 0) & np.isfinite(sd))

    # ---- C: opening range breakout
    for N, stop in itertools.product((5, 15, 30, 60), ("range", "none")):
        hi = np.nanmax(G[:, : N + 1], axis=1)
        lo = np.nanmin(G[:, : N + 1], axis=1)
        gross = np.full(nd, np.nan)
        traded = np.zeros(nd, bool)
        for i in range(nd):
            row = G[i]
            post = row[N + 1: NCOL - 2]
            up = np.flatnonzero(post > hi[i])
            dn = np.flatnonzero(post < lo[i])
            first_up = up[0] if len(up) else 10**9
            first_dn = dn[0] if len(dn) else 10**9
            if first_up == first_dn == 10**9:
                continue
            side = 1 if first_up < first_dn else -1
            k = N + 1 + min(first_up, first_dn) + 1  # entry: next minute
            entry = row[k]
            exit_ = row[-1]
            if stop == "range":
                rest = row[k + 1: NCOL - 1]
                hit = np.flatnonzero(rest < lo[i]) if side == 1 else np.flatnonzero(rest > hi[i])
                if len(hit):
                    exit_ = row[k + 1 + hit[0] + 1]
            gross[i] = side * (exit_ - entry)
            traded[i] = True
        add("orb", {"p1": f"N{N}", "p2": f"stop_{stop}"}, gross, traded)

    # ---- D: multi-day trend direction, held only inside the session
    close = pd.Series(G[:, -1])
    sess = G[:, -1] - G[:, 1]
    for L in (5, 20, 60, 120, 250):
        sig = np.sign(close - close.shift(L)).shift(1).to_numpy()  # known before today's open
        add("dtrend", {"p1": f"L{L}", "p2": "-"}, sig * sess, np.isfinite(sig) & (sig != 0))
    print(f"  {root} done [{time.time()-t0:.0f}s]", flush=True)

R = pd.DataFrame(rows)
R.to_csv(ROOT / f"artifacts/predictability/intraday_trend_{args.tag}_grid.csv", index=False)
pd.set_option("display.width", 250)
cols = ["market", "family", "p1", "p2", "n_early", "mean_ticks_early", "t_early", "n_late", "mean_ticks_late",
        "hit_late", "t_late", "sharpe_late"]
one = R[R.cost == "1x"]
summary = {}
for fam in ("gao", "tsmom", "orb", "dtrend"):
    f = one[one.family == fam]
    print(f"\n######## {fam}: top 6 by DESIGN t (2012-2018), with TEST (2019+) results, cost 1x")
    print(f.sort_values("t_early", ascending=False)[cols].head(6).round(3).to_string(index=False))
    print(f"   {fam}: variants {len(f)}, design t>2: {(f.t_early > 2).sum()}, test t>2: {(f.t_late > 2).sum()}, "
          f"test t<-2: {(f.t_late < -2).sum()}, corr(design t, test t) {f[['t_early', 't_late']].corr().iloc[0, 1]:+.2f}")
    picks = {}
    for mkt in MARKETS:
        g = f[f.market == mkt].sort_values("t_early", ascending=False)
        if len(g):
            b = g.iloc[0]
            b2 = R[(R.market == mkt) & (R.family == fam) & (R.p1 == b.p1) & (R.p2 == b.p2) & (R.cost == "2x")].iloc[0]
            picks[mkt] = {"p1": b.p1, "p2": b.p2, "t_early": float(b.t_early), "t_late": float(b.t_late),
                          "mean_ticks_late": float(b.mean_ticks_late), "sharpe_late": float(b.sharpe_late),
                          "t_late_2x": float(b2.t_late)}
            print(f"   pick {mkt}: {b.p1} {b.p2}  design t {b.t_early:+.2f} -> test t {b.t_late:+.2f} "
                  f"({b.mean_ticks_late:+.2f} ticks/trade, SR {b.sharpe_late:+.2f}; 2x cost t {b2.t_late:+.2f})")
    summary[fam] = picks
(ROOT / f"artifacts/predictability/intraday_trend_{args.tag}.json").write_text(json.dumps(summary, indent=1))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
