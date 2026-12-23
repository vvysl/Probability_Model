"""Bybit public trade archive (public.bybit.com/trading) -> 1-minute bars with signed flow, per symbol and month.

Raw ticks are streamed into memory and dropped; only the 1m aggregate is stored:
    OUT/{SYMBOL}/{YYYY-MM}.parquet   columns of pm.data.trades.COLUMNS, UTC minute index
    OUT/{SYMBOL}/_done.json          {month: [days included]}  (resume state, written after the parquet)
    OUT/symbols.json                 every USDT perpetual in the archive: first/last day, days, current status
    OUT/_log.txt                     one line per finished month

Resumable: rerunning skips months already complete; the latest month is redone when new days appear.
Delisted symbols stay in the archive, so the set is free of survivor bias.

    python -m pm.data.bybit_archive --out ~/Desktop/DATA/crypto/bybit_trades_1m [--symbols BTCUSDT,ETHUSDT]
        [--workers 3] [--min-free-gb 25] [--max-hours 10] [--plan]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import datetime as dt
import io
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pm.data.trades import read_bybit_trades, trades_to_1m

BASE = "https://public.bybit.com/trading/"
API = "https://api.bybit.com/v5/market/"
UA = {"User-Agent": "pm-data/0.1"}


LIST_PAUSE = 0.5  # seconds between directory listings: the archive sits behind a rate-limited CDN
THROTTLE_WAIT = 300  # seconds to back off after 403/429 (CDN rate block), times the attempt number


def _get(url: str, timeout: float = 60, tries: int = 6) -> bytes:
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if k == tries - 1 or e.code not in (403, 429, 500, 502, 503, 504):
                raise
            time.sleep(THROTTLE_WAIT * (k + 1) if e.code in (403, 429) else 2 ** k)
        except Exception:  # noqa: BLE001 - timeouts and connection resets are retried
            if k == tries - 1:
                raise
            time.sleep(2 ** k)
    raise RuntimeError("unreachable")


def list_symbols() -> list[str]:
    html = _get(BASE).decode()
    return sorted(s for s in re.findall(r'href="([^"/]+)/"', html) if s.endswith("USDT"))


def list_days(symbol: str) -> list[str]:
    html = _get(BASE + symbol + "/").decode()
    return sorted(re.findall(rf'href="{re.escape(symbol)}(\d{{4}}-\d{{2}}-\d{{2}})\.csv\.gz"', html))


def instrument_status() -> dict[str, dict]:
    """Current linear instruments: status (Trading, Closed, ...) and 24h turnover in USDT."""
    out, cursor = {}, ""
    while True:
        q = json.loads(_get(f"{API}instruments-info?category=linear&limit=1000&cursor={cursor}"))["result"]
        for i in q["list"]:
            out[i["symbol"]] = {"status": i["status"]}
        cursor = q.get("nextPageCursor") or ""
        if not cursor:
            break
    for t in json.loads(_get(f"{API}tickers?category=linear"))["result"]["list"]:
        out.setdefault(t["symbol"], {"status": "unknown"})["turnover24h"] = float(t.get("turnover24h") or 0)
    return out


def day_bars(symbol: str, day: str) -> pd.DataFrame:
    raw = _get(f"{BASE}{symbol}/{symbol}{day}.csv.gz", timeout=300)
    return trades_to_1m(read_bybit_trades(io.BytesIO(raw), compression="gzip") if raw else pd.DataFrame())


def do_month(symbol: str, month: str, days: list[str], out: str) -> tuple[str, str, list[str], int, float]:
    """Worker: build one month file. Returns (symbol, month, days done, rows, seconds)."""
    t0 = time.time()
    parts, ok = [], []
    for d in days:
        b = day_bars(symbol, d)
        parts.append(b)
        ok.append(d)
    m = pd.concat([p for p in parts if len(p)]) if any(len(p) for p in parts) else pd.DataFrame()
    if len(m):
        m = m[~m.index.duplicated(keep="first")].sort_index()  # a trade at 23:59:59.9 can share a minute only once
    folder = Path(out) / symbol
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / f".{month}.parquet.tmp"
    m.to_parquet(tmp, compression="zstd")
    os.replace(tmp, folder / f"{month}.parquet")
    return symbol, month, ok, len(m), time.time() - t0


def _done(out: Path, symbol: str) -> dict:
    f = out / symbol / "_done.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _mark(out: Path, symbol: str, month: str, days: list[str]) -> None:
    d = _done(out, symbol)
    d[month] = days
    f = out / symbol / "_done.json"
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, indent=0, sort_keys=True))
    os.replace(tmp, f)


def plan(out: Path, symbols: list[str], log=print) -> tuple[list[tuple[str, str, list[str]]], dict]:
    """Months still to build, and the symbol manifest."""
    status = instrument_status()
    cache_f = out / "_listing.json"
    cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
    today = dt.date.today().isoformat()
    days = {}
    for i, s in enumerate(symbols):
        hit = cache.get(s)
        if hit and hit["listed"] == today:
            days[s] = hit["days"]
            continue
        days[s] = list_days(s)
        cache[s] = {"listed": today, "days": days[s]}
        if i % 50 == 0:
            cache_f.write_text(json.dumps(cache))
            log(f"listed {i + 1}/{len(symbols)}")
        time.sleep(LIST_PAUSE)
    cache_f.write_text(json.dumps(cache))
    manifest = {s: {"first": v[0] if v else None, "last": v[-1] if v else None, "days": len(v),
                    "status": status.get(s, {}).get("status", "delisted"),
                    "turnover24h": status.get(s, {}).get("turnover24h", 0.0)} for s, v in days.items()}
    todo = []
    for s, v in days.items():
        done = _done(out, s)
        by_month = defaultdict(list)
        for d in v:
            by_month[d[:7]].append(d)
        for mth, ds in sorted(by_month.items()):
            if done.get(mth) != ds:
                todo.append((s, mth, ds))
    log(f"symbols {len(symbols)}, symbol-days {sum(len(v) for v in days.values())}, months to build {len(todo)}")
    return todo, manifest


def order(todo, manifest):
    """Trading symbols by 24h turnover (most liquid first), then delisted ones; months oldest first."""
    def key(x):
        m = manifest[x[0]]
        trading = m["status"] == "Trading"
        return (0 if trading else 1, -m["turnover24h"] if trading else 0, x[0], x[1])
    return sorted(todo, key=key)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-free-gb", type=float, default=25.0)
    ap.add_argument("--max-hours", type=float, default=0.0, help="stop submitting new work after this (0 = no limit)")
    ap.add_argument("--plan", action="store_true", help="only write symbols.json and print the plan")
    g = ap.parse_args(argv)
    out = Path(os.path.expanduser(g.out))
    out.mkdir(parents=True, exist_ok=True)
    logf = (out / "_log.txt").open("a")

    def log(msg):
        line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    syms = [s.strip() for s in g.symbols.split(",") if s.strip()] or list_symbols()
    todo, manifest = plan(out, syms, log)
    prev = json.loads((out / "symbols.json").read_text()) if (out / "symbols.json").exists() else {}
    prev.update(manifest)
    (out / "symbols.json").write_text(json.dumps(prev, indent=1, sort_keys=True))
    todo = order(todo, manifest)
    if g.plan:
        for s, m, ds in todo[:20]:
            log(f"plan {s} {m} {len(ds)} days")
        return 0
    t_end = time.time() + g.max_hours * 3600 if g.max_hours else float("inf")
    done_n, failed, rows, t0 = 0, 0, 0, time.time()
    with cf.ProcessPoolExecutor(g.workers) as ex:
        it = iter(todo)
        running = {}
        stop = None
        while True:
            while not stop and len(running) < g.workers * 2:
                if time.time() > t_end:
                    stop = "time limit"
                    break
                free = shutil.disk_usage(out).free / 1e9
                if free < g.min_free_gb:
                    stop = f"free disk {free:.1f} GB < {g.min_free_gb}"
                    break
                nxt = next(it, None)
                if nxt is None:
                    stop = "all months submitted"
                    break
                running[ex.submit(do_month, nxt[0], nxt[1], nxt[2], str(out))] = nxt
            if not running:
                break
            fin, _ = cf.wait(running, return_when=cf.FIRST_COMPLETED)
            for f in fin:
                s, m, ds = running.pop(f)
                try:
                    _, _, ok, n, sec = f.result()
                    _mark(out, s, m, ok)
                    done_n += 1
                    rows += n
                    el = (time.time() - t0) / 3600
                    log(f"ok {s} {m} days {len(ok)} rows {n} {sec:.0f}s | {done_n}/{len(todo)} months, {el:.2f} h")
                except Exception as e:  # noqa: BLE001 - one failed month must not stop the night
                    failed += 1
                    log(f"FAIL {s} {m}: {type(e).__name__}: {e}")
    log(f"stopped: {stop}; months {done_n}/{len(todo)}, failed {failed}, rows {rows}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
