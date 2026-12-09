"""Breakout bracket simulator: fills, stops, time exits, skips, causality."""

from __future__ import annotations

import numpy as np

from pm.breakout import NS_S, run_sequential, simulate_bracket, summarize

T0 = 1_700_000_000 * NS_S


def _path(mids, spread=0.25, inst=None, start_s=-5):
    n = len(mids)
    ts = T0 + (np.arange(n) + start_s) * NS_S
    mid = np.asarray(mids, float)
    inst = np.full(n, 7) if inst is None else np.asarray(inst)
    return ts, mid - spread / 2, mid + spread / 2, inst


def test_long_breakout_time_exit():
    # flat at 100 before t, then rises to 103 and stays
    mids = [100.0] * 5 + list(np.linspace(100, 103, 30)) + [103.0] * 100
    ts, b, a, i = _path(mids)
    tr = simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=2, stop_mult=1.0, fee=0.1)
    assert tr is not None and tr.side == 1 and tr.reason == "time"
    assert tr.entry >= 101.0  # filled at ask at/after the level
    assert np.isclose(tr.pnl, (103.0 - 0.125) - tr.entry - 0.1)


def test_short_breakout_then_stop():
    mids = [100.0] * 5 + list(np.linspace(100, 98.5, 10)) + list(np.linspace(98.5, 101, 20)) + [101.0] * 100
    ts, b, a, i = _path(mids)
    tr = simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=2, stop_mult=1.0, fee=0.1)
    assert tr is not None and tr.side == -1 and tr.reason == "stop"
    assert tr.pnl < 0
    assert tr.exit >= tr.entry + 1.0  # stop executed at ask beyond stop level


def test_no_breakout_no_trade():
    ts, b, a, i = _path([100.0] * 200)
    assert simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=2) is None


def test_roll_inside_window_skips():
    mids = [100.0] * 5 + list(np.linspace(100, 103, 30)) + [103.0] * 100
    inst = [7] * 60 + [8] * 75
    ts, b, a, i = _path(mids, inst=inst)
    assert simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=2) is None


def test_reference_uses_only_quotes_before_decision():
    """A quote at exactly t (or later) must not set the reference price."""
    mids = [100.0] * 5 + [100.0] * 200
    ts, b, a, i = _path(mids)
    a2, b2 = a.copy(), b.copy()
    k = int(np.searchsorted(ts, T0))  # row at t
    a2[k], b2[k] = 200.125, 199.875  # absurd quote at t
    tr1 = simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=2)
    tr2 = simulate_bracket(ts, b2, a2, i, T0, d=1.0, h_min=2)
    assert tr1 is None  # flat path -> no trade
    assert tr2 is not None and tr2.side == 1 and tr2.entry == 200.125  # ref stayed 100


def test_ignores_data_after_window():
    mids = [100.0] * 5 + list(np.linspace(100, 103, 30)) + [103.0] * 100
    ts, b, a, i = _path(mids)
    full = simulate_bracket(ts, b, a, i, T0, d=1.0, h_min=1)
    end = T0 + 60 * NS_S
    m = ts < end
    trunc = simulate_bracket(ts[m], b[m], a[m], i[m], T0, d=1.0, h_min=1)
    assert full == trunc


def test_sequential_blocks_overlap_and_summary():
    rng = np.random.default_rng(0)
    mids = 100 + np.cumsum(rng.choice([-0.25, 0.0, 0.25], 4000))
    ts, b, a, i = _path(mids, start_s=-60)
    dec = T0 + np.arange(0, 3000, 60) * NS_S  # every minute
    tr = run_sequential(ts, b, a, i, dec, np.full(len(dec), 0.75), np.ones(len(dec), bool), h_min=5)
    if len(tr) > 1:
        assert (np.diff(tr["decision_ns"].to_numpy()) >= 5 * 60 * NS_S).all()
    s = summarize(tr)
    assert s["n_decisions"] <= len(dec) // 5 + 1
