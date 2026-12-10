#!/usr/bin/env python3
"""Raw candle/volume pattern mining (no indicators) with a proper null.

Each candle (timeframe 1, 5, 15, 60 min) is encoded by three relative traits:
  ds  : direction x body size: doji (|body| <= 10% of range), or up/down with a
        small/mid/large body (terciles of |body| / trailing mean range, cut points
        from the design years)                                         -> 7
  loc : close location in the bar range: low / mid / high third        -> 3
  vb  : volume vs the usual volume at the same minute of day (log volume minus
        its mean over the previous 20 same-minute bars): low/normal/high -> 3
Patterns: k=1 and k=2 consecutive candles on the full 63-letter alphabet, k=3 on
the 21-letter ds x vb alphabet. Consecutive = no time gap between the bars.

Target: entry at the close of the first 1m bar after the pattern's last bar
(1 minute delay), exit h bars of the timeframe later, h in {1, 4, 16}; P&L in
ticks from the roll-clipped 1m close series. Windows that touch the forbidden
22:45-00:00 Europe/Warsaw period or a data gap are dropped.

Null: the same statistics with the forward-return series circularly shifted
by a random offset (keeps the autocorrelation of both series, breaks the
link). Selection on 2012-2018 (design): n >= 200, |mean| > round-trip cost and
|t| > T_SEL. "Replicated" = same sign on 2019-end (test) and net of cost > 0.
For the selected set we also trade it on the test period: every occurrence,
1 contract, in the design sign, net of cost.

Usage: python scripts/raw_patterns.py [--markets ES,NQ,...] [--tfs 1,5,15,60]
Output: artifacts/predictability/raw_patterns_{MARKET}.parquet-like csv + summary json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = Path("/Users/vvvvysl/Desktop/Quanqora/research/data/databento_cache")
OUT = ROOT / "artifacts/predictability/raw_patterns"
WAW = ZoneInfo("Europe/Warsaw")
SPECS = {  # tick, USD per tick, fees per round trip (USD)
    "ES": (0.25, 12.5, 4.5), "NQ": (0.25, 5.0, 4.5), "YM": (1.0, 5.0, 4.5),
    "RTY": (0.1, 5.0, 4.5), "GC": (0.1, 10.0, 4.5), "SI": (0.005, 25.0, 4.5),
    "CL": (0.01, 10.0, 4.5), "ZN": (1 / 64, 15.625, 3.5), "6E": (0.00005, 6.25, 4.5),
}
HS = (1, 4, 16)
SPLIT = pd.Timestamp("2019-01-01", tz="UTC")
T_SEL = 4.0
N_MIN = 200
FORBID_START = 22 * 60 + 45  # Warsaw minute of day

ap = argparse.ArgumentParser()
ap.add_argument("--markets", default=",".join(SPECS))
ap.add_argument("--tfs", default="1,5,15,60")
args = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def load(root: str) -> pd.DataFrame:
    df = pd.read_csv(CACHE / f"{root}_1m.csv")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").drop_duplicates("time")
    c = df["close"].to_numpy(float)
    d = np.r_[0.0, np.diff(c)]
    mad = pd.Series(np.abs(d)).rolling(20000, min_periods=2000).mean().shift(1)
    lim = (40 * mad).fillna(np.inf).to_numpy()
    df["p"] = c[0] + np.cumsum(np.clip(d, -lim, lim))  # roll-clipped close for P&L
    return df.reset_index(drop=True)


def resample(df: pd.DataFrame, tf: int) -> pd.DataFrame:
    if tf == 1:
        b = df[["time", "open", "high", "low", "close", "volume"]].copy()
        b["n"] = 1
    else:
        key = df["time"].dt.floor(f"{tf}min")
        b = df.groupby(key).agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                                close=("close", "last"), volume=("volume", "sum"), n=("close", "size"))
        b = b.reset_index().rename(columns={"index": "time"})
        b = b[b["n"] >= max(1, int(0.6 * tf))].reset_index(drop=True)
    b["end"] = b["time"] + pd.Timedelta(minutes=tf)
    return b


def encode(b: pd.DataFrame, tf: int, design: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    o, h, l, c, v = (b[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    rng = h - l
    scale = pd.Series(rng).ewm(span=100, min_periods=50).mean().shift(1).to_numpy()
    body = c - o
    doji = (np.abs(body) <= 0.1 * rng) | (rng == 0)
    rel = np.abs(body) / scale
    q = np.nanquantile(rel[design & ~doji & np.isfinite(rel)], [1 / 3, 2 / 3])
    size = np.digitize(rel, q)  # 0,1,2
    ds = np.where(doji, 0, np.where(body > 0, 1 + size, 4 + size))  # 0..6
    loc = np.where(rng > 0, np.minimum(((c - l) / np.where(rng > 0, rng, 1) * 3).astype(int), 2), 1)
    lv = np.log1p(v)
    mod = (b["time"].dt.hour * 60 + b["time"].dt.minute).to_numpy()
    base = pd.Series(lv).groupby(mod).transform(lambda s: s.rolling(20, min_periods=10).mean().shift(1)).to_numpy()
    rv = lv - base
    qv = np.nanquantile(rv[design & np.isfinite(rv)], [1 / 3, 2 / 3])
    vb = np.digitize(rv, qv)
    ok = np.isfinite(scale) & np.isfinite(rv)
    a63 = ds * 9 + loc * 3 + vb
    a21 = ds * 3 + vb
    return np.where(ok, a63, -1), np.where(ok, a21, -1)


def targets(df1: pd.DataFrame, b: pd.DataFrame, tf: int, tick: float) -> dict[int, np.ndarray]:
    """forward P&L in ticks for each bar, per horizon (NaN if invalid)."""
    ts = df1["time"].to_numpy("datetime64[ns]").astype(np.int64) + 60_000_000_000  # 1m bar end
    p = df1["p"].to_numpy()
    end = b["end"].to_numpy("datetime64[ns]").astype(np.int64)
    entry_t = end + 60_000_000_000  # close of the next 1m bar
    i_e = np.searchsorted(ts, entry_t, side="right") - 1
    ok_e = (i_e >= 0) & (entry_t - ts[np.clip(i_e, 0, None)] <= 60_000_000_000)
    waw = pd.DatetimeIndex(entry_t.astype("datetime64[ns]"), tz="UTC").tz_convert(WAW)
    emod = (waw.hour * 60 + waw.minute).to_numpy()
    out = {}
    for h in HS:
        L = h * tf
        exit_t = entry_t + L * 60_000_000_000
        i_x = np.searchsorted(ts, exit_t, side="right") - 1
        ok_x = (i_x >= 0) & (exit_t - ts[np.clip(i_x, 0, None)] <= 2 * 60_000_000_000)
        # no data gap inside: number of 1m bars spanned must be close to L
        span_ok = (i_x - i_e) >= 0.9 * L
        forbid = (emod >= FORBID_START) | (emod + L > FORBID_START) & (emod < FORBID_START)
        forbid |= (emod + L) >= 24 * 60 + 0  # crosses Warsaw midnight -> crosses the window too
        ok = ok_e & ok_x & span_ok & ~forbid
        f = np.full(len(end), np.nan)
        f[ok] = (p[i_x[ok]] - p[i_e[ok]]) / tick
        out[h] = f
    return out


def pattern_ids(a63: np.ndarray, a21: np.ndarray, consec: np.ndarray) -> dict[str, tuple[np.ndarray, int]]:
    k1 = a63.copy()
    prev63 = np.r_[-1, a63[:-1]]
    k2 = np.where((a63 >= 0) & (prev63 >= 0) & consec, prev63 * 63 + a63, -1)
    p1, p2 = np.r_[-1, a21[:-1]], np.r_[-1, -1, a21[:-2]]
    c2 = consec & np.r_[False, consec[:-1]]
    k3 = np.where((a21 >= 0) & (p1 >= 0) & (p2 >= 0) & c2, (p2 * 21 + p1) * 21 + a21, -1)
    return {"k1": (k1, 63), "k2": (k2, 63 * 63), "k3": (k3, 21 ** 3)}


def stats(pid: np.ndarray, npat: int, y: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, ...]:
    m = mask & (pid >= 0) & np.isfinite(y)
    n = np.bincount(pid[m], minlength=npat).astype(float)
    s = np.bincount(pid[m], weights=y[m], minlength=npat)
    ss = np.bincount(pid[m], weights=y[m] ** 2, minlength=npat)
    return n, s, ss


def tstat(n, s, ss):
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s / n
        var = ss / n - mean ** 2
        t = mean / np.sqrt(var / n)
    return mean, t


summary: dict = {}
all_rows = []
rng_g = np.random.default_rng(0)
for root in args.markets.split(","):
    tick, tv, fee = SPECS[root]
    cost = 1.0 + fee / tv  # ticks per round trip
    df1 = load(root)
    print(f"\n=== {root}: {len(df1):,} 1m bars, cost {cost:.2f} ticks [{time.time()-t0:.0f}s]", flush=True)
    summary[root] = {}
    for tf in (int(x) for x in args.tfs.split(",")):
        b = resample(df1, tf)
        design = (b["time"] < SPLIT).to_numpy()
        a63, a21 = encode(b, tf, design)
        st = b["time"].to_numpy("datetime64[ns]").astype(np.int64)
        en = b["end"].to_numpy("datetime64[ns]").astype(np.int64)
        consec = np.r_[False, st[1:] == en[:-1]]
        P = pattern_ids(a63, a21, consec)
        F = targets(df1, b, tf, tick)
        for h, y in F.items():
            shift = int(rng_g.integers(len(y) // 4, 3 * len(y) // 4))
            y_null = np.roll(y, shift)
            for kname, (pid, npat) in P.items():
                rec = {}
                for lab, yy in (("real", y), ("null", y_null)):
                    nd, sd_, ssd = stats(pid, npat, yy, design)
                    nt, st_, sst = stats(pid, npat, yy, ~design)
                    md, td = tstat(nd, sd_, ssd)
                    mt, tt = tstat(nt, st_, sst)
                    sel = (nd >= N_MIN) & (np.abs(md) > cost) & (np.abs(td) > T_SEL)
                    sign = np.sign(md)
                    rep = sel & (nt >= 30) & (np.sign(mt) == sign) & (sign * mt > cost)
                    # trade the selected set on the test period
                    ntr = nt[sel].sum()
                    pnl = (sign[sel] * st_[sel]).sum() - cost * ntr
                    # information regardless of cost: |t| > 3 on design, does the sign hold on test?
                    info = (nd >= N_MIN) & (np.abs(td) > 3) & (nt >= 30)
                    both = (nd >= N_MIN) & (nt >= N_MIN // 2) & np.isfinite(td) & np.isfinite(tt)
                    rec[lab] = {"n_selected": int(sel.sum()), "n_replicated": int(rep.sum()),
                                "test_trades": int(ntr), "test_net_ticks_per_trade": float(pnl / ntr) if ntr else float("nan"),
                                "n_info": int(info.sum()),
                                "info_sign_agree": float((np.sign(mt[info]) == np.sign(md[info])).mean()) if info.any() else float("nan"),
                                "info_gross_test_ticks": float(np.abs(mt[info]).mean()) if info.any() else float("nan"),
                                "corr_t": float(np.corrcoef(td[both], tt[both])[0, 1]) if both.sum() > 10 else float("nan")}
                    if lab == "real":
                        idx = np.flatnonzero(sel)
                        for j in idx:
                            all_rows.append({"market": root, "tf": tf, "h": h, "k": kname, "pid": int(j),
                                             "n_design": int(nd[j]), "mean_design": float(md[j]), "t_design": float(td[j]),
                                             "n_test": int(nt[j]), "mean_test": float(mt[j]), "t_test": float(tt[j]),
                                             "cost": cost})
                summary[root][f"tf{tf}_h{h}_{kname}"] = rec
                r, nl = rec["real"], rec["null"]
                print(f"  tf={tf:>2} h={h:>2} {kname}: |t|>3 {r['n_info']:4d} (null {nl['n_info']:4d}) sign-agree "
                      f"{r['info_sign_agree']:.2f} (null {nl['info_sign_agree']:.2f}) corr_t {r['corr_t']:+.2f} (null {nl['corr_t']:+.2f})"
                      f" | money: sel {r['n_selected']:3d} (null {nl['n_selected']:3d}) rep {r['n_replicated']:3d} "
                      f"test {r['test_trades']:6d} tr net {r['test_net_ticks_per_trade']:+6.2f}", flush=True)
        print(f"  [{root} tf={tf} done {time.time()-t0:.0f}s]", flush=True)
    pd.DataFrame(all_rows).to_csv(OUT / "selected_patterns.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
print(f"\ndone [{(time.time()-t0)/60:.1f} min]")
