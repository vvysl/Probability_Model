"""Redundancy filter for tv_pack vs the active alphabet-84 and within itself.

Spearman |rho| on rows sampled from several eras. A tv feature is dropped if it
is a near-duplicate (>= THR) of any alphabet-84 column, or of an earlier-kept tv
feature. Output: configs/tv_pack_filter.json (kept / dropped + reason).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm.state.tv_pack import TV_PACK_IDS, compute_tv_pack  # noqa: E402

THR = float(sys.argv[1]) if len(sys.argv) > 1 else 0.95
BLOCK, WARM, STEP = 150_000, 10_000, 5
CACHE = ROOT / "artifacts/run_tau45_n90/alphabet84.pkl"

bars = pd.read_csv(ROOT / "data/ES_1m.csv")
bars["time"] = pd.to_datetime(bars["time"], utc=True)
bars = bars.set_index("time")
A = pd.read_pickle(CACHE)
assert len(A) == len(bars), (len(A), len(bars))
starts = [int(len(bars) * f) for f in (0.15, 0.40, 0.65, 0.88)]
tv_parts, a_parts = [], []
for s in starts:
    b = bars.iloc[s : s + BLOCK]
    X = compute_tv_pack(b).iloc[WARM::STEP]
    tv_parts.append(X)
    a_parts.append(A.iloc[s : s + BLOCK].iloc[WARM::STEP])
    print("block", b.index[0].date(), len(X), flush=True)
TV = pd.concat(tv_parts)
AL = pd.concat(a_parts)
del A

def spearman(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank().corr()  # pearson on ranks; NaN pairwise

al_cols = [c for c in AL.columns if AL[c].notna().mean() > 0.5 and AL[c].nunique() > 1]
R = pd.concat([TV, AL[al_cols]], axis=1).rank()
C = R.corr(min_periods=2000).abs()

dropped: dict[str, dict] = {}
kept: list[str] = []
for f in TV_PACK_IDS:
    if TV[f].notna().mean() < 0.5 or TV[f].nunique() <= 1:
        dropped[f] = {"reason": "degenerate/NaN"}
        continue
    ca = C.loc[f, al_cols].dropna()
    if len(ca) and ca.max() >= THR:
        dropped[f] = {"reason": "dup_alphabet", "with": ca.idxmax(), "rho": round(float(ca.max()), 3)}
        continue
    if kept:
        ck = C.loc[f, kept].dropna()
        if len(ck) and ck.max() >= THR:
            dropped[f] = {"reason": "dup_tv", "with": ck.idxmax(), "rho": round(float(ck.max()), 3)}
            continue
    kept.append(f)

near = {f: (C.loc[f, al_cols].idxmax(), round(float(C.loc[f, al_cols].max()), 2)) for f in kept}
out = {"threshold": THR, "rows": int(len(TV)), "kept": kept, "dropped": dropped,
       "kept_max_rho_alphabet": {k: {"with": v[0], "rho": v[1]} for k, v in near.items()}}
(ROOT / "configs/tv_pack_filter.json").write_text(json.dumps(out, indent=1))
print("THR", THR, "kept", len(kept), "dropped", len(dropped))
for f, d in dropped.items():
    print(" drop", f, d)
