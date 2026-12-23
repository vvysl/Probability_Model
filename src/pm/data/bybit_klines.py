"""Bybit USDT perpetuals, delisted ones included: 1-minute candles and funding from the public API.

    OUT/plan.json                 frozen plan: per symbol group, wanted segments, where existing data lives
    OUT/{SYMBOL}_1m.parquet       time index (minute start, UTC); open high low close volume turnover
    OUT/{SYMBOL}_funding.parquet  time index; funding rate per settlement
    OUT/_state.json               finished symbols, rows, windows the API refused (retried on the next run)

What is fetched: whole history of delisted symbols, whole history of the TOP most traded symbols, the first
FIRST_DAYS days of all other symbols. Days already held in another folder (--have) are left out.
Candles follow Bybit's convention: open = previous close, quiet minutes are filled with volume 0.

    python -m pm.data.bybit_klines --out DIR --symbols-json symbols.json [--have DIR ...] [--plan] [--max-hours 12]
Exit code: 0 everything done, 1 some windows refused, 3 stopped by time or disk limit.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import json
import os
import shutil
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pm.data.bybit_archive import API, _get

MIN = 60_000
DAY = 86_400_000
WINDOW = 1000 * MIN
COLS = ["open", "high", "low", "close", "volume", "turnover"]


class Refused(RuntimeError):
    """The API kept answering with an error for this request."""


class Unknown(Refused):
    """The API does not know this symbol."""


class Pace:
    """At most `rate` request starts per second over all threads."""

    def __init__(self, rate: float):
        self.gap, self.next, self.lock = 1 / rate, 0.0, threading.Lock()

    def wait(self):
        with self.lock:
            at = max(self.next, time.monotonic())
            self.next = at + self.gap
        time.sleep(max(0.0, at - time.monotonic()))


PACE = Pace(20)  # the public limit is 120 per second


def call(path: str, tries: int = 7) -> list:
    msg = ""
    for k in range(tries):
        PACE.wait()
        r = json.loads(_get(API + path))
        if r["retCode"] == 0:
            return r["result"].get("list") or []
        msg = f"{r['retCode']} {r['retMsg']}"
        if "Symbol Is Invalid" in r["retMsg"]:
            raise Unknown(msg)
        time.sleep(5 if r["retCode"] == 10006 else 0.4 * 2 ** k)
    raise Refused(msg)


def life(symbol: str) -> tuple[int, int] | None:
    """First and last+1 millisecond (week resolution) with candles, from weekly bars."""
    ts = [int(x[0]) for x in call(f"kline?category=linear&symbol={symbol}&interval=W&start=0&limit=1000")]
    return (min(ts), max(ts) + 7 * DAY) if ts else None


def subtract(seg: tuple[int, int], have: list[tuple[int, int]]) -> list[list[int]]:
    """Parts of [a, b) not covered by the `have` intervals."""
    a, b = seg
    out = []
    for s, e in sorted(have):
        if e <= a or s >= b:
            continue
        if s > a:
            out.append([a, s])
        a = max(a, e)
    if a < b:
        out.append([a, b])
    return out


def windows(segments) -> list[tuple[int, int]]:
    return [(s, min(s + WINDOW, b)) for a, b in segments for s in range(a, b, WINDOW)]


def candles(symbol: str, a: int, b: int) -> np.ndarray:
    """Rows [ts, open, high, low, close, volume, turnover] with a <= ts < b, oldest first."""
    r = call(f"kline?category=linear&symbol={symbol}&interval=1&start={a}&end={b - 1}&limit=1000")
    m = np.array(r, dtype=float).reshape(-1, 7)[::-1]
    return m[(m[:, 0] >= a) & (m[:, 0] < b)]


def funding(symbol: str, a: int, b: int) -> list[tuple[int, float]]:
    out, end = [], b - 1
    while end >= a:
        r = call(f"funding/history?category=linear&symbol={symbol}&startTime={a}&endTime={end}&limit=200")
        out += [(int(x["fundingRateTimestamp"]), float(x["fundingRate"])) for x in r]
        if len(r) < 200:
            break
        end = min(int(x["fundingRateTimestamp"]) for x in r) - 1
    return out


def existing(folder: Path) -> dict[str, tuple[int, int]]:
    """Full days already held: {COIN}_1m.npz files with a `ts` array (ms, ns or datetime64)."""
    out = {}
    for p in sorted(folder.glob("*_1m.npz")):
        ts = np.load(p)["ts"]
        ts = ts.astype("datetime64[ms]").astype("int64") if ts.dtype.kind == "M" else \
            (ts // 10**6 if ts.max() > 10**16 else ts)
        out[p.name[:-len("_1m.npz")] + "USDT"] = (-(-int(ts.min()) // DAY) * DAY, (int(ts.max()) + MIN) // DAY * DAY)
    return out


def make_plan(symbols: dict, have_dirs: list[Path], top: int, first_days: int, end: int, ex) -> dict:
    have = {}
    for d in have_dirs:
        for s, seg in existing(d).items():
            have.setdefault(s, []).append({"dir": str(d), "from": seg[0], "to": seg[1]})
    live = sorted((s for s in symbols if symbols[s]["status"] == "Trading"), key=lambda s: -symbols[s]["turnover24h"])
    group = {s: "delisted" for s in symbols if symbols[s]["status"] != "Trading"}
    group.update({s: "top" if i < top else "first_days" for i, s in enumerate(live)})
    day_ms = lambda d: int(pd.Timestamp(d, tz="UTC").timestamp() * 1000)  # noqa: E731

    def bounds(s):
        try:
            return life(s), "no candles"
        except Unknown:
            return None, "unknown to the API"
        except Refused:  # fall back to the dates of the trade archive
            f, l = symbols[s].get("first"), symbols[s].get("last")
            return ((day_ms(f), day_ms(l) + DAY) if f else None), "refused"

    plan = {}
    for s, (w, note) in zip(group, ex.map(bounds, group)):
        if not w or w[0] >= end:
            plan[s] = {"group": group[s], "segments": [], "elsewhere": have.get(s, []), "note": note}
            continue
        a, b = w[0], min(w[1], end)
        if group[s] == "first_days":  # weekly start may precede the launch by up to 6 days
            b = min(b, a + (first_days + 7) * DAY)
        plan[s] = {"group": group[s], "elsewhere": have.get(s, []),
                   "segments": subtract((a, b), [(h["from"], h["to"]) for h in have.get(s, [])])}
    return plan


def _write(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name("." + path.name + ".tmp")
    df.to_parquet(tmp, compression="zstd")
    os.replace(tmp, path)


def fetch_symbol(symbol: str, segments, out: Path, ex) -> dict:
    def one(w):
        try:
            return candles(symbol, *w)
        except Refused as e:
            return str(e)

    ws = windows(segments)
    got = list(ex.map(one, ws))
    refused = [[*w, g] for w, g in zip(ws, got) if isinstance(g, str)]
    parts = [g for g in got if not isinstance(g, str) and len(g)]
    m = np.concatenate(parts) if parts else np.empty((0, 7))
    ix = pd.DatetimeIndex(pd.to_datetime(m[:, 0].astype("int64"), unit="ms", utc=True), name="time")
    if not (ix.is_monotonic_increasing and ix.is_unique):
        raise ValueError(f"{symbol}: candle times are not strictly increasing")
    _write(pd.DataFrame(m[:, 1:], index=ix, columns=COLS), out / f"{symbol}_1m.parquet")
    f = sorted({t: r for a, b in segments for t, r in funding(symbol, a, b)}.items())
    fx = pd.DatetimeIndex(pd.to_datetime([t for t, _ in f], unit="ms", utc=True), name="time")
    _write(pd.DataFrame({"funding": [r for _, r in f]}, index=fx, dtype=float), out / f"{symbol}_funding.parquet")
    return {"rows": len(m), "funding": len(f), "first": str(ix[0]) if len(ix) else None,
            "last": str(ix[-1]) if len(ix) else None, "refused": refused}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbols-json", required=True, help="{symbol: {status, turnover24h}} from bybit_archive")
    ap.add_argument("--have", nargs="*", default=[])
    ap.add_argument("--top", type=int, default=100)
    ap.add_argument("--first-days", type=int, default=60)
    ap.add_argument("--only", default="", help="comma-separated symbols of the plan")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=25)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--plan", action="store_true", help="write the plan and stop")
    g = ap.parse_args(argv)
    out = Path(os.path.expanduser(g.out))
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        with (out / "_log.txt").open("a") as f:
            f.write(line + "\n")

    def save(name, obj):
        tmp = out / f".{name}.tmp"
        tmp.write_text(json.dumps(obj, indent=1))
        os.replace(tmp, out / name)

    with cf.ThreadPoolExecutor(g.threads) as ex:
        if not (out / "plan.json").exists():
            end = int(time.time() * 1000) // DAY * DAY  # finished days only
            syms = json.loads(Path(os.path.expanduser(g.symbols_json)).read_text())
            save("plan.json", make_plan(syms, [Path(os.path.expanduser(d)) for d in g.have], g.top, g.first_days, end, ex))
        plan = json.loads((out / "plan.json").read_text())
        state = json.loads((out / "_state.json").read_text()) if (out / "_state.json").exists() else {}
        rank = {"delisted": 0, "top": 1, "first_days": 2}
        todo = [s for s in sorted(plan, key=lambda s: rank[plan[s]["group"]])
                if plan[s]["segments"] and (s not in state or state[s]["refused"]) and (not g.only or s in g.only.split(","))]
        total = sum(len(windows(plan[s]["segments"])) for s in todo)
        log(f"to do: {len(todo)} symbols, {total} candle requests " + str(
            {k: sum(len(windows(plan[s]["segments"])) for s in todo if plan[s]["group"] == k) for k in rank}))
        if g.plan:
            return 0
        t0, n, bad = time.time(), 0, 0
        for i, s in enumerate(todo, 1):
            free = shutil.disk_usage(out).free / 1e9
            if (g.max_hours and time.time() - t0 > g.max_hours * 3600) or free < g.min_free_gb:
                log(f"stopped at {i - 1}/{len(todo)}: free disk {free:.0f} GB, {(time.time() - t0) / 3600:.2f} h")
                return 3
            n += len(windows(plan[s]["segments"]))
            try:
                state[s] = fetch_symbol(s, plan[s]["segments"], out, ex)
            except Exception as e:  # noqa: BLE001 - one symbol must not stop the night
                bad += 1
                log(f"FAIL {s}: {type(e).__name__}: {e}")
                continue
            save("_state.json", state)
            bad += bool(state[s]["refused"])
            el = time.time() - t0
            log(f"{i}/{len(todo)} {plan[s]['group']} {s} rows {state[s]['rows']} funding {state[s]['funding']} "
                f"refused {len(state[s]['refused'])} | {n / el:.1f} req/s, left {(total - n) / max(n / el, 1e-9) / 3600:.1f} h")
        log(f"finished: {len(todo)} symbols, with problems {bad}")
        return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
