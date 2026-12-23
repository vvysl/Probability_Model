import numpy as np
import pandas as pd

from pm.data.perps import load_funding, load_perp_1m
from pm.data.trades import read_binance_aggtrades, read_bybit_trades, trades_to_1m
from pm.data.windows import daily_flat_mask, exit_before_window_mask


def _ticks():
    t = pd.to_datetime(["2024-01-01 00:00:05.000", "2024-01-01 00:00:30.000", "2024-01-01 00:00:59.900",
                        "2024-01-01 00:02:01.000"], utc=True)
    return pd.DataFrame({"time": t, "price": [10.0, 12.0, 11.0, 9.0], "size": [1.0, 2.0, 1.0, 3.0],
                         "side": [1, -1, 1, -1]})


def test_trades_to_1m_bars_and_flow():
    b = trades_to_1m(_ticks())
    assert list(b.index) == list(pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:02"], utc=True))
    r = b.iloc[0]
    assert (r.open, r.high, r.low, r.close) == (10.0, 12.0, 10.0, 11.0)
    assert (r.volume, r.buy_volume, r.sell_volume, r.trades) == (4.0, 2.0, 2.0, 3)
    assert np.isclose(r.vwap, (10 + 24 + 11) / 4)


def test_trades_to_1m_unsorted_input_same_result():
    t = _ticks()
    assert trades_to_1m(t.iloc[::-1]).equals(trades_to_1m(t))


def test_readers(tmp_path):
    by = tmp_path / "by.csv"
    by.write_text("timestamp,symbol,side,size,price,tickDirection\n"
                  "1717372804.4625,ADAUSDT,Buy,1373,0.4468,PlusTick\n"
                  "1717372805.0,ADAUSDT,Sell,10,0.4467,MinusTick\n")
    t = read_bybit_trades(by)
    assert list(t["side"]) == [1, -1]
    assert t["time"].iloc[0] == pd.Timestamp("2024-06-03 00:00:04.4625", tz="UTC")
    bn = tmp_path / "bn.csv"  # old headerless Binance format
    bn.write_text("164310926,1.75320,5,272722121,272722121,1622678401687,true\n"
                  "164310927,1.75330,12,272722122,272722123,1622678401687,false\n")
    t = read_binance_aggtrades(bn)
    assert list(t["side"]) == [-1, 1]  # buyer is maker -> taker sold
    assert t["time"].iloc[0] == pd.Timestamp(1622678401687, unit="ms", tz="UTC")


def test_perp_npz_roundtrip(tmp_path):
    ts = (pd.date_range("2024-01-01", periods=3, freq="1min", tz="UTC").asi8 // 10**6)
    np.savez(tmp_path / "x.npz", ts=ts, open=[1.0, 2, 3], high=[1.0, 2, 3], low=[1.0, 2, 3], close=[1.0, 2, 3],
             volume=[5.0, 5, 5])
    b = load_perp_1m(tmp_path / "x.npz")
    assert b.index[1] == pd.Timestamp("2024-01-01 00:01", tz="UTC") and b["close"].tolist() == [1, 2, 3]
    np.savez(tmp_path / "f.npz", ts=ts[:2], rate=[0.0001, -0.0002])
    assert load_funding(tmp_path / "f.npz").tolist() == [0.0001, -0.0002]


def test_flat_window_masks_and_dst():
    idx = pd.date_range("2024-03-29 21:40", "2024-04-01 00:00", freq="1min", tz="UTC")  # DST switch 03-31
    m = daily_flat_mask(idx, "22:45", "00:00", "Europe/Warsaw")
    loc = idx.tz_convert("Europe/Warsaw")
    assert m[(loc.hour == 22) & (loc.minute == 45)].all() and not m[(loc.hour == 22) & (loc.minute == 44)].any()
    x = exit_before_window_mask(idx, "22:45", "Europe/Warsaw")
    assert set(zip(loc[x].hour, loc[x].minute)) <= {(22, 44), (loc[-1].hour, loc[-1].minute)}
    assert x[-1]


def test_exit_mask_handles_gap_over_window():
    idx = pd.DatetimeIndex(pd.to_datetime(["2024-06-03 20:40", "2024-06-03 22:10"], utc=True))  # 22:40 / 00:10 Warsaw
    assert exit_before_window_mask(idx, "22:45", "Europe/Warsaw")[0]


def test_bybit_newest_first_file_keeps_execution_order(tmp_path):
    head = "timestamp,symbol,side,size,price\n"
    rows = ["60.1,X,Buy,1,10", "60.5,X,Buy,1,11", "60.5,X,Sell,1,12", "61.0,X,Buy,1,13", "61.0,X,Buy,1,14"]
    (tmp_path / "asc.csv").write_text(head + "\n".join(rows))
    (tmp_path / "desc.csv").write_text(head + "\n".join(rows[::-1]))
    a, d = (trades_to_1m(read_bybit_trades(tmp_path / f)) for f in ("asc.csv", "desc.csv"))
    pd.testing.assert_frame_equal(a, d)
    assert d["open"].iloc[0] == 10 and d["close"].iloc[0] == 14
