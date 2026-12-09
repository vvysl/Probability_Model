"""Volatility breakout (OCO stop bracket) simulator on 1-second BBO.

Pure numpy. Inputs are sorted 1s arrays: ts (int64 ns, ts_recv), bid, ask,
inst (instrument id). One bracket per decision; one position at a time.

Bracket at decision time t (the close of a 1m bar):
  ref   = mid of the last quote with ts < t (no quote within `max_stale_s` -> skip)
  long  : buy stop  at ref + d -> fills at the ask of the first second with ask >= ref + d
  short : sell stop at ref - d -> fills at the bid of the first second with bid <= ref - d
  window: [t, t + h); first trigger wins (OCO); both in one second -> ambiguous, skip
  stop  : long exits at bid of first second with bid <= fill - s*d (short mirrored)
  time  : otherwise exit at the last quote before t + h (long at bid, short at ask)
  roll  : instrument change inside the window -> skip (roll dates are known ahead)
PnL in points per contract, minus `fee` (round trip). Spread is paid through
bid/ask fills; 1s sampling cannot see intra-second paths (documented limit).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

NS_S = 1_000_000_000


@dataclass(frozen=True)
class Trade:
    decision_ns: int
    entry_ns: int
    exit_ns: int
    side: int
    entry: float
    exit: float
    pnl: float
    reason: str  # "stop" | "time"


def simulate_bracket(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    inst: np.ndarray,
    t_ns: int,
    d: float,
    h_min: int,
    stop_mult: float | None = 1.0,
    fee: float = 0.10,
    max_stale_s: float = 60.0,
) -> Trade | None:
    if not np.isfinite(d) or d <= 0:
        return None
    i0 = int(np.searchsorted(ts, t_ns, side="left"))  # first row with ts >= t
    if i0 == 0:
        return None
    if t_ns - ts[i0 - 1] > max_stale_s * NS_S:
        return None
    ref = 0.5 * (bid[i0 - 1] + ask[i0 - 1])
    end_ns = t_ns + h_min * 60 * NS_S
    i1 = int(np.searchsorted(ts, end_ns, side="left"))  # rows [i0, i1) in window
    if i1 - i0 < 2:
        return None
    if np.any(inst[i0 - 1 : i1] != inst[i0 - 1]):
        return None
    b, a = bid[i0:i1], ask[i0:i1]
    up = a >= ref + d
    dn = b <= ref - d
    j_up = int(np.argmax(up)) if up.any() else -1
    j_dn = int(np.argmax(dn)) if dn.any() else -1
    if j_up < 0 and j_dn < 0:
        return None
    if j_up >= 0 and j_dn >= 0 and j_up == j_dn:
        return None
    if j_dn < 0 or (j_up >= 0 and j_up < j_dn):
        side, j, fill = 1, j_up, float(a[j_up])
    else:
        side, j, fill = -1, j_dn, float(b[j_dn])
    # exit search strictly after the entry second
    reason = "time"
    k_exit = len(b) - 1
    if stop_mult is not None and j + 1 < len(b):
        if side == 1:
            hit = b[j + 1 :] <= fill - stop_mult * d
        else:
            hit = a[j + 1 :] >= fill + stop_mult * d
        if hit.any():
            k_exit = j + 1 + int(np.argmax(hit))
            reason = "stop"
    if k_exit <= j:  # entered on the very last second of the window
        k_exit = j
    exit_px = float(b[k_exit]) if side == 1 else float(a[k_exit])
    pnl = (exit_px - fill) * side - fee
    return Trade(int(t_ns), int(ts[i0 + j]), int(ts[i0 + k_exit]), side, fill, exit_px, pnl, reason)


def run_sequential(
    ts: np.ndarray,
    bid: np.ndarray,
    ask: np.ndarray,
    inst: np.ndarray,
    decisions_ns: np.ndarray,
    dists: np.ndarray,
    take: np.ndarray,
    h_min: int,
    stop_mult: float | None = 1.0,
    fee: float = 0.10,
) -> pd.DataFrame:
    """Walk decisions in time order; a bracket blocks new ones until t + h."""
    order = np.argsort(decisions_ns, kind="stable")
    busy_until = np.iinfo(np.int64).min
    rows = []
    n_dec = 0
    for i in order:
        t = int(decisions_ns[i])
        if not take[i] or t < busy_until:
            continue
        n_dec += 1
        busy_until = t + h_min * 60 * NS_S
        tr = simulate_bracket(ts, bid, ask, inst, t, float(dists[i]), h_min, stop_mult, fee)
        if tr is not None:
            rows.append(tr.__dict__)
    df = pd.DataFrame(rows, columns=list(Trade.__dataclass_fields__))
    df.attrs["n_decisions"] = n_dec
    return df


def summarize(trades: pd.DataFrame, point_value: float = 50.0) -> dict:
    n = len(trades)
    out = {"n_decisions": int(trades.attrs.get("n_decisions", 0)), "n_trades": n}
    if n == 0:
        return out
    p = trades["pnl"].to_numpy(float)
    eq = np.cumsum(p)
    dd = float(np.min(eq - np.maximum.accumulate(eq)))
    sd = float(p.std(ddof=1)) if n > 1 else float("nan")
    out.update({
        "fill_rate": n / max(out["n_decisions"], 1),
        "hit": float((p > 0).mean()),
        "mean_pts": float(p.mean()),
        "t_stat": float(p.mean() / sd * np.sqrt(n)) if n > 1 and sd > 0 else float("nan"),
        "total_pts": float(p.sum()),
        "total_usd": float(p.sum() * point_value),
        "max_dd_pts": dd,
        "stop_frac": float((trades["reason"] == "stop").mean()),
        "long_frac": float((trades["side"] == 1).mean()),
    })
    return out
