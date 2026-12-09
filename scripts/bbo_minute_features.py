#!/usr/bin/env python3
"""Aggregate Databento bbo-1s (read-only, external dir) into causal 1-minute features.

Needs the `databento` package (not in this repo's venv) — run with any python
that has it, e.g. the Quanqora venv:
    <python-with-databento> scripts/bbo_minute_features.py [ROOT=ES] [OUT_SUFFIX]
No Quanqora code is imported; only the .dbn.zst files are read. Aggregation
logic lives in pm.bbo (pure pandas, tested in tests/test_bbo_causal.py).

Output: data/{ROOT}_bbo_1m{OUT_SUFFIX}.csv  (gitignored; CSV so any pandas reads it)
"""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

import databento as db
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR / "src"))
from pm.bbo import aggregate_bbo_rows  # noqa: E402
from pm.instruments import spec  # noqa: E402

BBO_DIR = Path(os.environ.get(
    "BBO_DIR", "/Users/vvvvysl/Desktop/Quanqora/research/data/databento_l2/bbo-1s"))
root = sys.argv[1] if len(sys.argv) > 1 else "ES"
suffix = sys.argv[2] if len(sys.argv) > 2 else ""

files = sorted(p for p in BBO_DIR.glob(f"{root}_*.dbn.zst")
               if re.match(rf"^{root}_\d{{8}}_\d{{8}}", p.name))
print(len(files), "files", flush=True)
parts = []
prev_mid, prev_inst = np.nan, -1
t0 = time.time()
for f in files:
    df = db.DBNStore.from_file(f).to_df()
    agg, prev_mid, prev_inst = aggregate_bbo_rows(
        df, prev_mid=prev_mid, prev_inst=prev_inst,
        tick=spec(root)["tick"], jump_pts=spec(root)["jump_pts"])
    parts.append(agg)
    print(f"{f.name}: {len(df):,} rows -> {len(agg):,} min  [{time.time()-t0:.0f}s]", flush=True)

out = pd.concat(parts).sort_index()
out = out[~out.index.duplicated(keep="last")]  # chunk-boundary minutes
out.index.name = "time"
dest = ROOT_DIR / "data" / f"{root}_bbo_1m{suffix}.csv"
out.astype("float64").to_csv(dest)
print(out.shape, out.index[0], out.index[-1], "->", dest)
