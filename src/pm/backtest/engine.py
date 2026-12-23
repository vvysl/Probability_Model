"""Bar-by-bar execution engine.

Timing: a decision taken at the close of bar i is filled at the open of bar i + delay (default 1).
Positions change by closing the old one fully and opening the new one (no partial scaling).
Stops are checked on each bar's high/low from the fill bar on; a gap through the stop fills at the open.
`exit_mask[j]` forces flat at the close of bar j (daily windows, session ends); `no_entry[j]` blocks entries
filled on bar j (exits still fill). A trading-window rule needs both: exit before the window, no entry inside it.
Funding (perpetuals): at each funding time the holder pays position * price * rate (long pays rate > 0).

All money is in price units x quantity. Pass `risk` (price distance per unit, e.g. 0.75 ATR) to also get
results in R per trade. Multiply by a point value outside the engine for dollars.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    """Per side, per unit: fixed price units + basis points of price. Stops pay `stop_extra` more (price units)."""

    per_side: float = 0.0
    per_side_bps: float = 0.0
    stop_extra: float = 0.0

    def side(self, price: float) -> float:
        return self.per_side + price * self.per_side_bps * 1e-4


@dataclass
class Result:
    trades: pd.DataFrame
    pnl: pd.Series  # net mark-to-market P&L per bar (price units x qty), costs and funding at their bar

    def daily(self, tz: str = "UTC", roll_hours: float = 0.0) -> pd.Series:
        """P&L per trading day; roll_hours shifts the day boundary (e.g. 6 for futures sessions in New York)."""
        t = self.pnl.index.tz_convert(tz).tz_localize(None) + pd.Timedelta(hours=roll_hours)
        return self.pnl.groupby(t.normalize()).sum()


TRADE_COLUMNS = ["entry_time", "exit_time", "side", "qty", "entry_px", "exit_px", "gross", "costs",
                 "funding", "net", "risk", "net_r", "bars", "reason"]


def run(bars: pd.DataFrame, decide: Callable[[int, float], Optional[float]], decisions: Optional[np.ndarray] = None,
        stop: Optional[np.ndarray] = None, risk: Optional[np.ndarray] = None, costs: Costs = Costs(),
        exit_mask: Optional[np.ndarray] = None, no_entry: Optional[np.ndarray] = None,
        funding: Optional[pd.Series] = None, delay: int = 1) -> Result:
    """Run a strategy.

    decide(i, position) -> target signed quantity, or None to keep; called at the close of bar i where
    decisions[i] is True (all bars if None). stop[i] / risk[i]: stop distance and risk unit (price) for a
    position decided at bar i (NaN = no stop).
    """
    if delay < 1:
        raise ValueError("delay must be >= 1: a decision at a close cannot fill on the same bar")
    n = len(bars)
    idx = bars.index
    o, h, l, c = (bars[k].to_numpy(float).tolist() for k in ("open", "high", "low", "close"))
    dec = np.ones(n, bool) if decisions is None else np.asarray(decisions, bool)
    xm = np.zeros(n, bool) if exit_mask is None else np.asarray(exit_mask, bool)
    ne = np.zeros(n, bool) if no_entry is None else np.asarray(no_entry, bool)
    stp = np.full(n, np.nan) if stop is None else np.asarray(stop, float)
    rsk = np.full(n, np.nan) if risk is None else np.asarray(risk, float)
    fund = [0.0] * n
    if funding is not None and len(funding):
        f = funding[(funding.index > idx[0]) & (funding.index <= idx[-1])]
        j = np.searchsorted(idx.asi8, f.index.asi8, side="left")  # first bar at/after the funding time
        for jj, r in zip(j.tolist(), f.to_numpy(float).tolist()):
            fund[jj] += r
    dec_l, xm_l, ne_l = dec.tolist(), xm.tolist(), ne.tolist()

    pnl = [0.0] * n
    trades = []
    pos = 0.0
    st = {}
    pending = {}  # fill bar -> (target, stop distance, risk)

    def open_pos(j, target, sd, rk):
        nonlocal pos
        px = o[j]
        fee = costs.side(px) * abs(target)
        pnl[j] -= fee
        side = 1.0 if target > 0 else -1.0
        lvl = px - side * sd if np.isfinite(sd) else None
        st.update(i0=j, px=px, side=side, qty=abs(target), lvl=lvl, risk=rk, costs=fee, fund=0.0, mark=px)
        pos = target

    def close_pos(j, px, reason, extra=0.0):
        nonlocal pos
        q, sd = st["qty"], st["side"]
        fee = (costs.side(px) + extra) * q
        pnl[j] += sd * q * (px - st["mark"]) - fee
        gross = sd * q * (px - st["px"])
        tc = st["costs"] + fee
        net = gross - tc + st["fund"]
        rk = st["risk"]
        trades.append((idx[st["i0"]], idx[j], sd, q, st["px"], px, gross, tc, st["fund"], net, rk,
                       net / (q * rk) if rk and np.isfinite(rk) and rk > 0 else np.nan, j - st["i0"] + 1, reason))
        pos = 0.0
        st.clear()

    for j in range(n):
        p = pending.pop(j, None)
        if p is not None:
            target, sd, rk = p
            if target != pos:
                if pos != 0:
                    close_pos(j, o[j], "signal")
                if target != 0 and not ne_l[j]:  # entries blocked inside no_entry bars, exits are not
                    open_pos(j, target, sd, rk)
        if pos != 0:
            lvl = st["lvl"]
            if lvl is not None and ((st["side"] > 0 and l[j] <= lvl) or (st["side"] < 0 and h[j] >= lvl)):
                fill = min(lvl, o[j]) if st["side"] > 0 else max(lvl, o[j])
                if j == st["i0"]:
                    fill = lvl  # entry bar: open was the entry, stop sits beyond it
                close_pos(j, fill, "stop", costs.stop_extra)
        if pos != 0:
            if fund[j]:
                fp = -pos * c[j] * fund[j]
                st["fund"] += fp
                pnl[j] += fp
            pnl[j] += pos * (c[j] - st["mark"])
            st["mark"] = c[j]
            if xm_l[j] or j == n - 1:
                close_pos(j, c[j], "window" if xm_l[j] else "end")
        if dec_l[j] and j + delay < n:
            t = decide(j, pos)
            if t is not None:
                pending[j + delay] = (float(t), stp[j], rsk[j])

    T = pd.DataFrame(trades, columns=TRADE_COLUMNS)
    return Result(T, pd.Series(pnl, index=idx, name="pnl"))


def run_targets(bars: pd.DataFrame, target: np.ndarray, **kw) -> Result:
    """Target position per bar (NaN = no decision at that bar)."""
    tg = np.asarray(target, float)
    return run(bars, lambda i, pos: None if np.isnan(tg[i]) else tg[i], decisions=~np.isnan(tg), **kw)
