#!/usr/bin/env python3
"""Price behaviour around FOMC, CPI and NFP releases on 9 futures.

Windows (New York time, last 1m close at or before each cut, 5 min tolerance):
  FOMC pre-drift  : D-1 14:00 -> D 13:55   (2012: -> D 12:25)
  FOMC reaction   : D 14:00 -> D 14:30, and D 14:00 -> D 16:00
  FOMC next day   : D 16:00 -> D+1 16:00
  CPI/NFP pre     : D-1 16:00 -> D 08:25
  CPI/NFP first   : D 08:25 -> D 08:45
  CPI/NFP rest    : D 08:45 -> D 16:00
Control: the same clock windows on all non-event trading days (no FOMC, CPI or
NFP on D or D-1 for the windows that span the previous day).

Reported per event, window and market: mean points on event days, the same on
control days, Welch t of the difference, abs-move ratio (event / control),
early (<2019) and late (>=2019) t, and the per-trade net result of the obvious
trade (long the pre-FOMC window; follow the first 15 minutes after CPI/NFP until
16:00) after 1 round trip (1 tick + fees), with its t-stat.

Output: artifacts/predictability/event_scan.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.events import CPI, FOMC_SCHEDULED, NFP  # noqa: E402

CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
NY = ZoneInfo("America/New_York")
MARKETS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
SPLIT_YEAR = 2019
FIVE = pd.Timedelta(minutes=5).value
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


def at(s: pd.Series, days: pd.DatetimeIndex, hh: int, mm: int) -> np.ndarray:
    """Price at NY wall-clock hh:mm on each day (asof, 5 min tolerance)."""
    q = pd.DatetimeIndex([pd.Timestamp(d.date(), tz=NY) + pd.Timedelta(hours=hh, minutes=mm)
                          for d in days]).tz_convert("UTC").asi8
    ts = s.index.asi8
    i = np.searchsorted(ts, q, side="right") - 1
    ok = (i >= 0) & (q - ts[np.clip(i, 0, None)] <= FIVE)
    out = np.full(len(q), np.nan)
    out[ok] = s.to_numpy()[i[ok]]
    return out


def welch(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return float((a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))


def tstat(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std(ddof=1) * np.sqrt(len(x))) if len(x) > 2 else float("nan")


fomc = pd.DatetimeIndex(pd.to_datetime(FOMC_SCHEDULED))
cpi = pd.DatetimeIndex(pd.to_datetime(CPI))
nfp = pd.DatetimeIndex(pd.to_datetime(NFP))
any_event = fomc.union(cpi).union(nfp)

out: dict = {}
for root, (tick, tv, fee) in MARKETS.items():
    s = load(root)
    loc = s.index.tz_convert(NY)
    days = pd.DatetimeIndex(sorted(set(loc[(loc.hour == 9) & (loc.minute == 31)].normalize().tz_localize(None))))
    days = days[days.dayofweek < 5]
    prev = days[:-1].append(pd.DatetimeIndex([pd.NaT]))  # placeholder, replaced below
    prev = pd.DatetimeIndex(np.r_[np.datetime64("NaT"), days.values[:-1]])
    nxt = pd.DatetimeIndex(np.r_[days.values[1:], np.datetime64("NaT")])
    cost = tick + fee / tv * tick
    P = pd.DataFrame(index=days)
    for name, hh, mm in (("p1400", 14, 0), ("p1355", 13, 55), ("p1225", 12, 25), ("p1430", 14, 30),
                         ("p1600", 16, 0), ("p0825", 8, 25), ("p0845", 8, 45)):
        P[name] = at(s, days, hh, mm)
    P["prev1400"] = P["p1400"].shift(1).where(pd.Series(prev, index=days).notna().to_numpy())
    P["prev1600"] = P["p1600"].shift(1)
    P["next1600"] = P["p1600"].shift(-1)
    pre_end = np.where(days.year == 2012, P["p1225"], P["p1355"])
    W = pd.DataFrame(index=days)
    W["fomc_pre"] = pre_end - P["prev1400"]
    W["fomc_react30"] = P["p1430"] - P["p1400"]
    W["fomc_react_close"] = P["p1600"] - P["p1400"]
    W["fomc_nextday"] = P["next1600"] - P["p1600"]
    W["macro_pre"] = P["p0825"] - P["prev1600"]
    W["macro_first"] = P["p0845"] - P["p0825"]
    W["macro_rest"] = P["p1600"] - P["p0845"]
    W["year"] = days.year
    is_fomc, is_cpi, is_nfp = days.isin(fomc), days.isin(cpi), days.isin(nfp)
    prev_event = pd.Series(days.isin(any_event), index=days).shift(1, fill_value=False).to_numpy()
    next_event = pd.Series(days.isin(any_event), index=days).shift(-1, fill_value=False).to_numpy()
    ctrl = ~days.isin(any_event) & ~prev_event & ~next_event
    res = {}
    print(f"\n=== {root}  days {len(days):,}  FOMC {is_fomc.sum()}  CPI {is_cpi.sum()}  NFP {is_nfp.sum()}  "
          f"control {ctrl.sum()}  cost {cost/tick:.2f} ticks")
    print(f"{'event/window':24s} {'n':>4s} {'mean':>9s} {'ctrl':>9s} {'t diff':>7s} {'|x| ratio':>9s} "
          f"{'t<2019':>7s} {'t>=2019':>7s} | {'trade net':>10s} {'t':>6s} {'t<2019':>7s} {'t>=2019':>7s}")
    specs = [("FOMC", is_fomc, w) for w in ("fomc_pre", "fomc_react30", "fomc_react_close", "fomc_nextday")]
    specs += [(ev, m, w) for ev, m in (("CPI", is_cpi), ("NFP", is_nfp)) for w in ("macro_pre", "macro_first", "macro_rest")]
    for ev, mask, w in specs:
        x = W.loc[mask, w].to_numpy()
        c = W.loc[ctrl, w].to_numpy()
        yrs = W.loc[mask, "year"].to_numpy()
        fin = np.isfinite(x)
        x, yrs = x[fin], yrs[fin]
        c = c[np.isfinite(c)]
        rec = {"n": int(len(x)), "mean": float(x.mean()), "ctrl_mean": float(c.mean()), "t_diff": welch(x, c),
               "absratio": float(np.abs(x).mean() / np.abs(c).mean()),
               "t_early": tstat(x[yrs < SPLIT_YEAR]), "t_late": tstat(x[yrs >= SPLIT_YEAR])}
        trade = None
        if w == "fomc_pre":
            trade = x - cost  # long into the announcement
            ty = yrs
        elif w == "macro_rest":
            first = W.loc[mask, "macro_first"].to_numpy()[fin]
            ok = np.isfinite(first) & (first != 0)
            trade = np.sign(first[ok]) * x[ok] - cost  # follow the first 15 minutes
            ty = yrs[ok]
        if trade is not None:
            rec.update({"trade_net": float(trade.mean()), "trade_t": tstat(trade),
                        "trade_t_early": tstat(trade[ty < SPLIT_YEAR]), "trade_t_late": tstat(trade[ty >= SPLIT_YEAR])})
        res[f"{ev}:{w}"] = rec
        tr = (f"{rec['trade_net']:+10.4f} {rec['trade_t']:+6.2f} {rec['trade_t_early']:+7.2f} {rec['trade_t_late']:+7.2f}"
              if trade is not None else "")
        print(f"{ev+':'+w:24s} {rec['n']:4d} {rec['mean']:+9.4f} {rec['ctrl_mean']:+9.4f} {rec['t_diff']:+7.2f} "
              f"{rec['absratio']:9.2f} {rec['t_early']:+7.2f} {rec['t_late']:+7.2f} | {tr}", flush=True)
    out[root] = res

(ROOT / "artifacts/predictability/event_scan.json").write_text(json.dumps(out, indent=1))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
