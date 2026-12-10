#!/usr/bin/env python3
"""Where in the 24h clock does each market earn its return?

Each US trading day D is cut at New York times (DST-aware):
    post   : D-1 16:00 -> D-1 18:00   (after the cash close, incl. settlement)
    asia   : D-1 18:00 -> D   02:00
    europe : D   02:00 -> D   09:30
    am     : D   09:30 -> D   12:00
    pm     : D   12:00 -> D   16:00
    night = post+asia+europe, day = am+pm.
Price at a cut = last 1m close at or before it (residual roll jumps clipped as
in the other scans). Days where 09:30 or 16:00 has no bar within 5 minutes
(holidays, half days) are dropped; weekends fall into Monday's night.

Per market and segment: mean points/day, t-stat, annualised Sharpe of holding
only that segment, net of one round trip per day (1 tick + fees), and the same
split into 2012-2018 vs 2019-end as an out-of-sample check.

Output: artifacts/predictability/session_split.json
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
MARKETS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
SEGS = ["post", "asia", "europe", "am", "pm"]
GROUPS = {"night": ["post", "asia", "europe"], "day": ["am", "pm"], "all": SEGS}
SPLIT_YEAR = 2019
t0 = time.time()


def load(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    # bar time is the bar open; its close is known one minute later
    return pd.Series(c[0] + np.cumsum(np.clip(d, -lim, lim)), index=t + pd.Timedelta(minutes=1))


def asof(s: pd.Series, when: pd.DatetimeIndex, tol: pd.Timedelta) -> np.ndarray:
    ts = s.index.asi8
    q = when.asi8
    i = np.searchsorted(ts, q, side="right") - 1
    ok = (i >= 0) & (q - ts[np.clip(i, 0, None)] <= tol.value)
    out = np.full(len(q), np.nan)
    out[ok] = s.to_numpy()[i[ok]]
    return out


def cut(days: pd.DatetimeIndex, hh: int, mm: int, shift_days: np.ndarray | int = 0) -> pd.DatetimeIndex:
    local = [pd.Timestamp(d.date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm) for d in days]
    idx = pd.DatetimeIndex(local)
    if not isinstance(shift_days, int) or shift_days:
        idx = pd.DatetimeIndex([x - pd.Timedelta(days=int(k)) for x, k in zip(idx, np.broadcast_to(shift_days, len(idx)))])
    return idx.tz_convert("UTC")


out: dict = {}
for root, (tick, tv, fee) in MARKETS.items():
    s = load(root)
    loc = s.index.tz_convert(NY)
    days = pd.DatetimeIndex(sorted(set(loc[(loc.hour == 9) & (loc.minute == 31)].normalize().tz_localize(None))))
    days = days[days.dayofweek < 5]
    prev = np.r_[np.nan, np.diff(days.values).astype("timedelta64[D]").astype(float)]
    # previous trading day offset (1 normally, 3 after a weekend, more after holidays)
    prev_off = np.nan_to_num(prev, nan=1).astype(int)
    T = {
        "c_prev": cut(days, 16, 0, prev_off), "e_prev": cut(days, 18, 0, prev_off),
        "x2": cut(days, 2, 0), "o": cut(days, 9, 30), "noon": cut(days, 12, 0), "c": cut(days, 16, 0),
    }
    five, wide = pd.Timedelta(minutes=5), pd.Timedelta(hours=3)
    P = pd.DataFrame({
        "c_prev": asof(s, T["c_prev"], five), "e_prev": asof(s, T["e_prev"], wide),
        "x2": asof(s, T["x2"], wide), "o": asof(s, T["o"], five),
        "noon": asof(s, T["noon"], five), "c": asof(s, T["c"], five),
    }, index=days)
    P = P.iloc[1:].dropna()
    R = pd.DataFrame({
        "post": P["e_prev"] - P["c_prev"], "asia": P["x2"] - P["e_prev"], "europe": P["o"] - P["x2"],
        "am": P["noon"] - P["o"], "pm": P["c"] - P["noon"],
    })
    price = P["c_prev"]
    cost = tick + fee / tv * tick  # points per round trip
    res = {}
    print(f"\n=== {root}  {R.index[0].date()} -> {R.index[-1].date()}  days {len(R):,}  cost {cost/tick:.2f} ticks"
          f"\n{'seg':7s} {'pts/day':>9s} {'t':>6s} {'share':>6s} {'SR gross':>8s} {'SR net':>7s} | "
          f"{'t <2019':>8s} {'t >=2019':>8s} {'SRnet <2019':>11s} {'SRnet >=2019':>12s}")
    total = R[SEGS].sum(axis=1)
    for name in SEGS + list(GROUPS):
        x = R[GROUPS[name]].sum(axis=1) if name in GROUPS else R[name]
        r_pct = x / price
        r_net = (x - cost) / price
        sr = lambda v: v.mean() / v.std() * np.sqrt(252) if v.std() > 0 else np.nan  # noqa: E731
        tt = lambda v: v.mean() / v.std() * np.sqrt(len(v))  # noqa: E731
        early, late = x.index.year < SPLIT_YEAR, x.index.year >= SPLIT_YEAR
        rec = {"pts_day": float(x.mean()), "t": float(tt(x)), "share": float(x.sum() / total.sum()),
               "sr_gross": float(sr(r_pct)), "sr_net": float(sr(r_net)),
               "t_early": float(tt(x[early])), "t_late": float(tt(x[late])),
               "sr_net_early": float(sr(r_net[early])), "sr_net_late": float(sr(r_net[late]))}
        if name == "all":  # buy and hold pays no daily round trip
            rec["sr_net"], rec["sr_net_early"], rec["sr_net_late"] = rec["sr_gross"], float(sr(r_pct[early])), float(sr(r_pct[late]))
        res[name] = rec
        print(f"{name:7s} {rec['pts_day']:+9.4f} {rec['t']:+6.2f} {rec['share']:+6.2f} {rec['sr_gross']:+8.2f} "
              f"{rec['sr_net']:+7.2f} | {rec['t_early']:+8.2f} {rec['t_late']:+8.2f} {rec['sr_net_early']:+11.2f} "
              f"{rec['sr_net_late']:+12.2f}", flush=True)
    out[root] = res

(ROOT / "artifacts/predictability/session_split.json").write_text(json.dumps(out, indent=1))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
