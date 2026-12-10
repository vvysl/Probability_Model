#!/usr/bin/env python3
"""Bid/ask at fixed New York clock times from Databento bbo-1s files.

For every trading day and each cut (09:30, 16:00, 18:00 ET by default) take the
first 1s BBO snapshot at or after the cut (within 60 s): that is the quote a
market order sent at the cut would meet. Only rows within a few minutes of a
cut are kept while reading, so memory stays small.

Usage (needs databento):
    <python-with-databento> scripts/bbo_cut_quotes.py NQ [ES ...]
        [--tz Europe/Warsaw --cuts 22:44,00:00,00:15,00:30,01:00 --tag warsaw]
Output: data/{ROOT}_cut_quotes[_{tag}].csv  (day, cut, ts, bid, ask, bid_sz, ask_sz, inst)
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import databento as db
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BBO_DIR = Path(os.environ.get(
    "BBO_DIR", "/Users/vvvvysl/Desktop/Quanqora/research/data/databento_l2/bbo-1s"))
ap = argparse.ArgumentParser()
ap.add_argument("roots", nargs="*", default=["NQ"])
ap.add_argument("--tz", default="America/New_York")
ap.add_argument("--cuts", default="09:30,16:00,18:00")
ap.add_argument("--tag", default="")
args = ap.parse_args()
NY = ZoneInfo(args.tz)  # local clock of the cuts
CUTS = tuple(tuple(int(v) for v in c.split(":")) for c in args.cuts.split(","))

for root in args.roots:
    t0 = time.time()
    rows = []
    for f in sorted(BBO_DIR.glob(f"{root}_*.dbn.zst")):
        df = db.DBNStore.from_file(f).to_df()
        idx = pd.DatetimeIndex(df.index).tz_convert(NY)
        mins = idx.hour * 60 + idx.minute
        near = np.zeros(len(df), bool)
        for hh, mm in CUTS:
            c = hh * 60 + mm
            near |= (mins >= c) & (mins < c + 2)
        df, idx = df[near], idx[near]
        df = df[(df["bid_px_00"] > 0) & (df["ask_px_00"] >= df["bid_px_00"])]
        idx = pd.DatetimeIndex(df.index).tz_convert(NY)
        day = idx.normalize()
        for hh, mm in CUTS:
            m = (idx.hour == hh) & (idx.minute == mm)
            sub = df[m].assign(day=day[m].tz_localize(None))
            first = sub.groupby("day").head(1)  # first snapshot at/after the cut (within 60 s)
            rows.append(pd.DataFrame({
                "day": first["day"].dt.strftime("%Y-%m-%d"), "cut": f"{hh:02d}:{mm:02d}",
                "ts": pd.DatetimeIndex(first.index).tz_convert("UTC").astype(str),
                "bid": first["bid_px_00"].to_numpy(float), "ask": first["ask_px_00"].to_numpy(float),
                "bid_sz": first["bid_sz_00"].to_numpy(float), "ask_sz": first["ask_sz_00"].to_numpy(float),
                "inst": first["instrument_id"].to_numpy(np.int64)}))
        print(f"  {f.name} [{time.time()-t0:.0f}s]", flush=True)
    out = pd.concat(rows).drop_duplicates(["day", "cut"]).sort_values(["day", "cut"])
    dest = ROOT / f"data/{root}_cut_quotes{'_' + args.tag if args.tag else ''}.csv"
    out.to_csv(dest, index=False)
    print(f"{root}: {len(out):,} quotes -> {dest}", flush=True)
