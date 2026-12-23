import gzip
import json

import pandas as pd

import pm.data.bybit_archive as A

CSV = ("timestamp,symbol,side,size,price,tickDirection,trdMatchID,grossValue,homeNotional,foreignNotional\n"
       "{t0},XUSDT,Buy,2,10.0,PlusTick,a,0,2,20\n{t1},XUSDT,Sell,1,11.0,MinusTick,b,0,1,11\n")


def fake_get(url, timeout=60, tries=6):
    if url.endswith(".csv.gz"):
        day = url[-17:-7]
        t0 = pd.Timestamp(day, tz="UTC").timestamp() + 5
        return gzip.compress(CSV.format(t0=t0, t1=t0 + 70).encode())
    if url.endswith("/trading/"):
        return b'<a href="XUSDT/">XUSDT/</a><a href="XUSD/">XUSD/</a>'
    if url.endswith("/XUSDT/"):
        return b"".join(f'<a href="XUSDT2024-01-{d:02d}.csv.gz">x</a>'.encode() for d in (30, 31)) + \
            b'<a href="XUSDT2024-02-01.csv.gz">x</a>'
    if "instruments-info" in url:
        return json.dumps({"result": {"list": [{"symbol": "XUSDT", "status": "Trading"}], "nextPageCursor": ""}}).encode()
    if "tickers" in url:
        return json.dumps({"result": {"list": [{"symbol": "XUSDT", "turnover24h": "5"}]}}).encode()
    raise AssertionError(url)


def test_end_to_end_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_get", fake_get)
    monkeypatch.setattr(A, "LIST_PAUSE", 0)
    assert A.list_symbols() == ["XUSDT"]
    s, m, ok, n, _ = A.do_month("XUSDT", "2024-01", ["2024-01-30", "2024-01-31"], str(tmp_path))
    assert ok == ["2024-01-30", "2024-01-31"] and n == 4
    b = pd.read_parquet(tmp_path / "XUSDT" / "2024-01.parquet")
    assert b.index[0] == pd.Timestamp("2024-01-30 00:00", tz="UTC") and b["buy_volume"].iloc[0] == 2
    assert b["sell_volume"].iloc[1] == 1 and b.index[1] == pd.Timestamp("2024-01-30 00:01", tz="UTC")
    A._mark(tmp_path, "XUSDT", "2024-01", ok)
    todo, man = A.plan(tmp_path, ["XUSDT"], log=lambda *_: None)
    assert [(t[0], t[1]) for t in todo] == [("XUSDT", "2024-02")]  # January complete, February left
    assert man["XUSDT"]["status"] == "Trading" and man["XUSDT"]["days"] == 3


def test_cli_runs_in_process(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "_get", fake_get)
    monkeypatch.setattr(A, "LIST_PAUSE", 0)

    class Pool:  # run workers in-process so the fake network applies
        def __init__(self, n):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def submit(self, fn, *a):
            import concurrent.futures as cf
            f = cf.Future()
            f.set_result(fn(*a))
            return f

    monkeypatch.setattr(A.cf, "ProcessPoolExecutor", Pool)
    assert A.main(["--out", str(tmp_path), "--min-free-gb", "0"]) == 0
    done = json.loads((tmp_path / "XUSDT" / "_done.json").read_text())
    assert set(done) == {"2024-01", "2024-02"}
    assert "stopped: all months submitted; months 2/2, failed 0," in (tmp_path / "_log.txt").read_text()
