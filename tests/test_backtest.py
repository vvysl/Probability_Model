import numpy as np
import pandas as pd
import pytest

from pm.backtest import Costs, run, run_targets


def bars(o, h=None, l=None, c=None):
    o = np.asarray(o, float)
    idx = pd.date_range("2024-01-01", periods=len(o), freq="1min", tz="UTC")
    return pd.DataFrame({"open": o, "high": o if h is None else h, "low": o if l is None else l,
                         "close": o if c is None else c}, index=idx)


def test_fill_on_next_bar_open_and_pnl_matches_trades():
    b = bars([10, 11, 12, 13, 14], c=[10.5, 11.5, 12.5, 13.5, 14.5])
    tg = [1, np.nan, np.nan, 0, np.nan]
    r = run_targets(b, tg, costs=Costs(per_side=0.1))
    t = r.trades.iloc[0]
    assert t.entry_px == 11 and t.exit_px == 14 and t.reason == "signal"
    assert np.isclose(t.net, 3 - 0.2) and np.isclose(r.pnl.sum(), r.trades.net.sum())


def test_decision_cannot_fill_on_same_bar():
    with pytest.raises(ValueError):
        run_targets(bars([1, 2]), [1, np.nan], delay=0)


def test_stop_intrabar_and_gap():
    b = bars([100, 100, 99, 95], h=[100, 100, 99, 95], l=[100, 99.5, 97, 95], c=[100, 100, 98, 95])
    r = run_targets(b, [1, np.nan, np.nan, np.nan], stop=np.full(4, 2.0), costs=Costs(stop_extra=0.25))
    t = r.trades.iloc[0]
    assert t.reason == "stop" and t.exit_px == 98 and np.isclose(t.net, -2 - 0.25)
    b2 = bars([100, 100, 90, 90], h=[100, 100, 90, 90], l=[100, 100, 89, 89], c=[100, 100, 90, 90])
    t2 = run_targets(b2, [1, np.nan, np.nan, np.nan], stop=np.full(4, 2.0)).trades.iloc[0]
    assert t2.exit_px == 90  # gapped through the stop: filled at the open


def test_short_stop_and_r_units():
    b = bars([100, 100, 101, 103], h=[100, 100, 103, 103], l=[100, 100, 100, 103])
    t = run_targets(b, [-1, np.nan, np.nan, np.nan], stop=np.full(4, 2.0), risk=np.full(4, 2.0)).trades.iloc[0]
    assert t.exit_px == 102 and np.isclose(t.net_r, -1.0)


def test_exit_mask_and_no_entry():
    b = bars([1, 2, 3, 4, 5, 6])
    xm = np.array([0, 0, 1, 0, 0, 0], bool)
    ne = np.array([0, 0, 0, 1, 0, 0], bool)
    r = run_targets(b, [1, np.nan, 1, 1, np.nan, np.nan], exit_mask=xm, no_entry=ne)
    assert list(r.trades.reason) == ["window", "end"]
    assert r.trades.exit_px.iloc[0] == 3 and r.trades.entry_px.iloc[1] == 5  # bar 2 decision blocked at bar 3


def test_reversal_and_funding():
    b = bars([100, 100, 100, 100, 100])
    f = pd.Series([0.001], index=[b.index[2]])
    r = run_targets(b, [1, -1, np.nan, np.nan, np.nan], funding=f)
    assert list(r.trades.side) == [1, -1]
    assert np.isclose(r.trades.funding.iloc[1], 0.1)  # short receives positive funding
    assert np.isclose(r.pnl.sum(), r.trades.net.sum())


def test_callback_sees_position():
    b = bars(np.arange(10.0) + 100)
    seen = []

    def decide(i, pos):
        seen.append(pos)
        return 1.0 if pos == 0 else None

    run(b, decide)
    assert seen[0] == 0 and seen[1] == 1  # decision at bar 0 filled at bar 1 open, seen at bar 1 close
