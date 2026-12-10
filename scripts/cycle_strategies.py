#!/usr/bin/env python3
"""Strategies under the "flat 22:45-00:00 Warsaw time" rule.

Constraint (user's account): no position from 22:45 to 00:00 Europe/Warsaw
(CET/CEST, DST handled by the tz database). Everything else is allowed, so a
position lives in a daily cycle that fits inside one Warsaw calendar day:
    entry  E_D = D 00:00 Warsaw + DELAY   (Sunday 18:00 ET reopen = Monday 00:00)
    exit   X_D = D 22:44 Warsaw           (~16:44 ET; Friday's exit is the last of the week)
Price at a time = last 1m close at or before it (entry within 10 min, exit
within 75 min: in the DST-mismatch weeks 22:44 Warsaw falls into the CME
maintenance hour). Residual roll jumps clipped as in the other scans.

Per market and cycle: c_D = P(X_D) - P(E_D) (capturable), g_D = P(E_D) - P(X_{D-1})
(the forced-flat gap incl. weekends; not capturable).

Strategies (P&L as fraction of notional, Sharpe on all cycles):
  long    : long every cycle, 1 round trip per cycle, vs buy-and-hold c+g.
  tsmom_L : sign of the L-cycle trend of exit prices (known before entry),
            size = 10% annual vol target / trailing 60-cycle vol, cap 5x;
            forced: re-entered each cycle (|w| round trips per cycle);
            free  : held through the gap, pays only |w_D - w_{D-1}| (what the
            rule costs). L in 20, 60, 120, 250 and "blend" (mean of the 4 signs).
            Portfolio = equal-risk average over the markets trading that day.
  fomc    : long E_D -> 13:55 ET on FOMC days (12:25 ET in 2012) vs the same
            window on non-event Tue-Thu cycles.
Costs per round trip: 1 tick + fees ("assumed"); "bbo" uses measured half-
spreads at the entry and exit cut (data/{ROOT}_cut_quotes_warsaw.csv) where
available. Design 2012-2018, test 2019-end; 20-day block bootstrap CIs.

Usage: python scripts/cycle_strategies.py [--delay 30]
Output: artifacts/predictability/cycle_strategies.json
"""
from __future__ import annotations

import argparse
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
WAW, NY = ZoneInfo("Europe/Warsaw"), ZoneInfo("America/New_York")
MARKETS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
INDICES = ("ES", "NQ", "YM", "RTY")
LOOKBACKS = (20, 60, 120, 250)
TARGET = 0.10 / np.sqrt(252)
CAP = 5.0
SPLIT_YEAR = 2019
ap = argparse.ArgumentParser()
ap.add_argument("--delay", type=int, default=30, help="minutes after 00:00 Warsaw to enter")
args = ap.parse_args()
t0 = time.time()


def load(root: str) -> pd.Series:
    df = pd.read_csv(CACHE / f"{root}_1m.csv", usecols=["time", "close"])
    t = pd.to_datetime(df["time"], utc=True)
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    return pd.Series(c[0] + np.cumsum(np.clip(d, -lim, lim)), index=t + pd.Timedelta(minutes=1))


def asof(s: pd.Series, q_utc: np.ndarray, tol_min: int) -> np.ndarray:
    ts = s.index.asi8
    i = np.searchsorted(ts, q_utc, side="right") - 1
    ok = (i >= 0) & (q_utc - ts[np.clip(i, 0, None)] <= tol_min * 60_000_000_000)
    out = np.full(len(q_utc), np.nan)
    out[ok] = s.to_numpy()[i[ok]]
    return out


def local_times(days: pd.DatetimeIndex, tz: ZoneInfo, hh: int, mm: int) -> np.ndarray:
    return pd.DatetimeIndex([pd.Timestamp(d.date(), tz=tz) + pd.Timedelta(hours=hh, minutes=mm)
                             for d in days]).tz_convert("UTC").asi8


def sr(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else float("nan")


def boot(a: np.ndarray, b: np.ndarray | None = None, block: int = 20, n_boot: int = 3000) -> dict:
    rng = np.random.default_rng(0)
    n = len(a)
    nb = int(np.ceil(n / block))
    v = np.empty(n_boot)
    for i in range(n_boot):
        ix = (rng.integers(0, n - block, nb)[:, None] + np.arange(block)).ravel()[:n]
        v[i] = sr(a[ix]) - (sr(b[ix]) if b is not None else 0.0)
    base = sr(a) - (sr(b) if b is not None else 0.0)
    return {"est": base, "lo": float(np.quantile(v, 0.025)), "hi": float(np.quantile(v, 0.975)),
            "p_le_0": float((v <= 0).mean())}


def bbo_cost(root: str, tick: float, fee_ticks: float, entry_cut: str) -> float | None:
    p = ROOT / f"data/{root}_cut_quotes_warsaw.csv"
    if not p.exists():
        return None
    q = pd.read_csv(p)
    hs = ((q["ask"] - q["bid"]) / 2).groupby(q["cut"]).mean()
    if "22:44" not in hs or entry_cut not in hs:
        return None
    return float(hs["22:44"] + hs[entry_cut]) + fee_ticks * tick


# ---------------------------------------------------------------- build cycles
all_days = pd.bdate_range("2012-01-02", "2026-11-11")
fomc = pd.DatetimeIndex(pd.to_datetime(FOMC_SCHEDULED))
other = pd.DatetimeIndex(pd.to_datetime(CPI)).union(pd.to_datetime(NFP)).union(fomc)
E_utc = local_times(all_days, WAW, 0, args.delay)
X_utc = local_times(all_days, WAW, 22, 44)
F_utc = np.where(all_days.year == 2012, local_times(all_days, NY, 12, 25), local_times(all_days, NY, 13, 55))
entry_cut = f"{args.delay // 60:02d}:{args.delay % 60:02d}"

C, Gp, PX, PRICE, COST = {}, {}, {}, {}, {}
fomc_rows = {}
for root, (tick, tv, fee) in MARKETS.items():
    s = load(root)
    pe, px = asof(s, E_utc, 10), asof(s, X_utc, 75)
    pf = asof(s, F_utc, 5)
    ok = np.isfinite(pe) & np.isfinite(px)
    c = pd.Series(np.where(ok, px - pe, np.nan), index=all_days)
    pxs = pd.Series(np.where(ok, px, np.nan), index=all_days)
    gap = pd.Series(pe, index=all_days) - pxs.ffill().shift(1)
    C[root], Gp[root], PX[root] = c, gap.where(ok), pxs
    PRICE[root] = pd.Series(pe, index=all_days).where(ok)
    fee_ticks = fee / tv
    COST[root] = {"assumed": tick * (1 + fee_ticks), "bbo": bbo_cost(root, tick, fee_ticks, entry_cut)}
    fomc_rows[root] = pd.Series(pf - pe, index=all_days)
    print(f"{root}: cycles {int(ok.sum()):,}  cost assumed {COST[root]['assumed']/tick:.2f}t"
          + (f", bbo {COST[root]['bbo']/tick:.2f}t" if COST[root]["bbo"] else "") + f"  [{time.time()-t0:.0f}s]",
          flush=True)

out: dict = {"delay_min": args.delay, "costs_ticks": {r: {k: (v / MARKETS[r][0] if v else None) for k, v in c.items()}
                                                     for r, c in COST.items()}}
years = all_days.year.to_numpy()
early, late = years < SPLIT_YEAR, years >= SPLIT_YEAR

# ---------------------------------------------------------------- 1) long cycle vs buy-and-hold
print(f"\n### long every cycle (entry 00:{args.delay:02d} Warsaw, exit 22:44) vs buy-and-hold")
print(f"{'mkt':4s} {'cost':7s} {'SR cyc':>6s} {'SR BH':>6s} {'diff [95% CI]':>22s} {'p<=0':>5s} | {'d<2019':>6s} {'d>=2019':>7s}"
      f" | gap share of BH return")
out["long"] = {}
for root in INDICES + ("GC",):
    tick = MARKETS[root][0]
    ok = C[root].notna() & Gp[root].notna()
    px = PRICE[root][ok]
    bh = ((C[root] + Gp[root])[ok] / px).to_numpy()
    for cname in ("assumed", "bbo"):
        cst = COST[root][cname]
        if cst is None:
            continue
        cyc = ((C[root][ok] - cst) / px).to_numpy()
        b = boot(cyc, bh)
        e_, l_ = early[ok.to_numpy()], late[ok.to_numpy()]
        rec = {"sr_cycle": sr(cyc), "sr_bh": sr(bh), "diff": b, "diff_early": sr(cyc[e_]) - sr(bh[e_]),
               "diff_late": sr(cyc[l_]) - sr(bh[l_]), "gap_share": float(Gp[root][ok].sum() / (C[root] + Gp[root])[ok].sum())}
        out["long"][f"{root}:{cname}"] = rec
        print(f"{root:4s} {cname:7s} {rec['sr_cycle']:6.2f} {rec['sr_bh']:6.2f} {b['est']:+6.2f} [{b['lo']:+.2f},{b['hi']:+.2f}]"
              f" {b['p_le_0']:5.2f} | {rec['diff_early']:+6.2f} {rec['diff_late']:+7.2f} | {rec['gap_share']:+.2f}", flush=True)

# ---------------------------------------------------------------- 2) trend following
print("\n### trend following (10% vol target per market), forced daily flat vs free holding")
X = pd.DataFrame(PX)
Cy = pd.DataFrame(C)
G = pd.DataFrame(Gp)
P = pd.DataFrame(PRICE)
# trailing vol of exit-to-exit changes, in fraction of price, known before entry
dX = X.ffill().diff().where(X.notna())
vol = (dX / X.ffill().shift(1)).rolling(60, min_periods=40).std().shift(1)
sig = {}
for L in LOOKBACKS:
    sig[f"L{L}"] = np.sign(X.ffill() - X.ffill().shift(L)).shift(1)
sig["blend"] = sum(sig[f"L{L}"] for L in LOOKBACKS) / len(LOOKBACKS)
cost_frac = pd.DataFrame({r: COST[r]["assumed"] / P[r] for r in MARKETS})
out["tsmom"] = {}
print(f"{'signal':7s} {'mode':6s} {'SR all':>6s} {'[95% CI]':>15s} {'SR<2019':>7s} {'SR>=2019':>8s} {'ann vol%':>8s} "
      f"{'turn/yr':>7s} | per-market SR (all)")
for name, sgn in sig.items():
    w = (sgn * (TARGET / vol)).clip(-CAP, CAP)
    w = w.where(Cy.notna() & G.notna())
    forced = w * Cy / P - w.abs() * cost_frac
    w_free = w.fillna(0.0)
    free = w * (Cy + G) / P - (w_free - w_free.shift(1)).abs() * cost_frac
    for mode, pnl, turn in (("forced", forced, w.abs()), ("free", free, (w_free - w_free.shift(1)).abs())):
        port = pnl.mean(axis=1, skipna=True)
        valid = pnl.notna().sum(axis=1) >= 3
        pv = port[valid].to_numpy()
        yv = years[valid.to_numpy()]
        b = boot(pv)
        per = {r: sr(pnl[r].dropna().to_numpy()) for r in MARKETS}
        rec = {"sr": b, "sr_early": sr(pv[yv < SPLIT_YEAR]), "sr_late": sr(pv[yv >= SPLIT_YEAR]),
               "ann_vol": float(np.nanstd(pv) * np.sqrt(252)),
               "turnover_per_yr": float(turn.sum(axis=1)[valid].mean() * 252 / len(MARKETS)), "per_market": per}
        out["tsmom"][f"{name}:{mode}"] = rec
        print(f"{name:7s} {mode:6s} {b['est']:6.2f} [{b['lo']:+.2f},{b['hi']:+.2f}] {rec['sr_early']:7.2f} "
              f"{rec['sr_late']:8.2f} {100*rec['ann_vol']:8.2f} {rec['turnover_per_yr']:7.1f} | "
              + " ".join(f"{r}:{v:+.2f}" for r, v in per.items()), flush=True)

# ---------------------------------------------------------------- 3) pre-FOMC inside the allowed window
print(f"\n### pre-FOMC: long from 00:{args.delay:02d} Warsaw to 13:55 ET (net of assumed cost)")
out["fomc"] = {}
is_f = all_days.isin(fomc)
prev_other = pd.Series(all_days.isin(other), index=all_days)
ctrl = (~all_days.isin(other)) & (~prev_other.shift(-1, fill_value=False).to_numpy()) & all_days.dayofweek.isin([1, 2, 3])
for root in INDICES:
    tick = MARKETS[root][0]
    x = fomc_rows[root] - COST[root]["assumed"]
    e = x[is_f].dropna()
    c = x[ctrl].dropna()
    tt = lambda v: float(v.mean() / v.std() * np.sqrt(len(v)))  # noqa: E731
    rng = np.random.default_rng(0)
    sims = np.array([rng.choice(c.to_numpy(), len(e), replace=False).mean() for _ in range(5000)])
    rec = {"n": int(len(e)), "mean_pts": float(e.mean()), "t": tt(e), "t_early": tt(e[e.index.year < SPLIT_YEAR]),
           "t_late": tt(e[e.index.year >= SPLIT_YEAR]), "ctrl_mean_pts": float(c.mean()),
           "placebo_p": float((sims >= e.mean()).mean())}
    out["fomc"][root] = rec
    print(f"{root:4s} n={rec['n']} mean {rec['mean_pts']:+8.2f} pts ({rec['mean_pts']/tick:+.0f} ticks) t {rec['t']:+.2f} "
          f"(<2019 {rec['t_early']:+.2f}, >=2019 {rec['t_late']:+.2f}) | control {rec['ctrl_mean_pts']:+.2f} | "
          f"placebo p {rec['placebo_p']:.3f}", flush=True)

(ROOT / "artifacts/predictability/cycle_strategies.json").write_text(json.dumps(out, indent=1, default=float))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
