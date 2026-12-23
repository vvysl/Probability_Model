import json

import numpy as np
import pandas as pd
import pytest

import pm.data.bybit_klines as K

T0 = int(pd.Timestamp("2024-01-01", tz="UTC").timestamp() * 1000)  # a Monday
LIFE = {"DEADUSDT": (T0, T0 + 3 * K.DAY), "LIVEUSDT": (T0, T0 + 200 * K.DAY), "NEWUSDT": (T0, T0 + 200 * K.DAY)}


def arg(url, k):
    return url.split(k + "=")[1].split("&")[0]


def fake_get(url, **kw):
    a, b = LIFE[arg(url, "symbol")]
    if "funding" in url:
        lo, hi = int(arg(url, "startTime")), int(arg(url, "endTime"))
        ts = [t for t in range(a, b, 3_600_000) if lo <= t <= hi][-200:][::-1]
        L = [{"fundingRateTimestamp": str(t), "fundingRate": "0.0001"} for t in ts]
    elif "interval=W" in url:
        L = [[str(t)] for t in range(a, b, 7 * K.DAY)][::-1]
    else:
        lo, hi = int(arg(url, "start")), int(arg(url, "end"))
        ts = range(max(a, lo), min(b, hi + 1), K.MIN)
        L = [[str(t), "1", "2", "0.5", "1.5", "3", "4"] for t in ts][-1000:][::-1]
    return json.dumps({"retCode": 0, "retMsg": "OK", "result": {"list": L}}).encode()


@pytest.fixture
def net(monkeypatch):
    monkeypatch.setattr(K, "_get", fake_get)
    monkeypatch.setattr(K, "PACE", K.Pace(1e9))


def test_subtract():
    assert K.subtract((0, 10), [(2, 5), (7, 20)]) == [[0, 2], [5, 7]]
    assert K.subtract((0, 10), []) == [[0, 10]] and K.subtract((3, 5), [(0, 9)]) == []


def test_download_skips_existing_days_and_is_complete(tmp_path, net):
    have = tmp_path / "have"
    have.mkdir()
    ts = np.arange(T0 + 10 * K.DAY + 5 * K.MIN, T0 + 199 * K.DAY, K.MIN)  # first day partial
    np.savez(have / "LIVE_1m.npz", ts=ts.astype("datetime64[ms]").astype("datetime64[ns]"))
    sj = tmp_path / "s.json"
    sj.write_text(json.dumps({"DEADUSDT": {"status": "delisted", "turnover24h": 0},
                              "LIVEUSDT": {"status": "Trading", "turnover24h": 9},
                              "NEWUSDT": {"status": "Trading", "turnover24h": 1}}))
    a = ["--out", str(tmp_path / "o"), "--symbols-json", str(sj), "--have", str(have), "--top", "1",
         "--first-days", "5", "--min-free-gb", "0"]
    assert K.main(a) == 0
    d = {s: pd.read_parquet(tmp_path / "o" / f"{s}_1m.parquet") for s in LIFE}
    assert len(d["DEADUSDT"]) == 3 * 1440 and len(d["NEWUSDT"]) == 12 * 1440
    days = d["LIVEUSDT"].index.floor("D").unique()
    assert len(days) == 12 and (d["LIVEUSDT"].groupby(d["LIVEUSDT"].index.floor("D")).size() == 1440).all()
    assert not ((days >= pd.Timestamp(T0 + 11 * K.DAY, unit="ms", tz="UTC"))
                & (days < pd.Timestamp(T0 + 199 * K.DAY, unit="ms", tz="UTC"))).any()
    assert len(pd.read_parquet(tmp_path / "o" / "NEWUSDT_funding.parquet")) == 12 * 24  # more than one page
    log = tmp_path / "o" / "_log.txt"
    K.main(a)
    assert "to do: 0 symbols" in log.read_text()


def test_refused_window_is_recorded_and_retried(tmp_path, net, monkeypatch):
    monkeypatch.setattr(K.time, "sleep", lambda s: None)
    bad = {"on": True}

    def flaky(url, **kw):
        if bad["on"] and f"interval=1&start={T0}&" in url:
            return json.dumps({"retCode": 10016, "retMsg": "svc error", "result": {}}).encode()
        return fake_get(url)

    monkeypatch.setattr(K, "_get", flaky)
    sj = tmp_path / "s.json"
    sj.write_text(json.dumps({"DEADUSDT": {"status": "delisted", "turnover24h": 0}}))
    a = ["--out", str(tmp_path / "o"), "--symbols-json", str(sj), "--min-free-gb", "0"]
    assert K.main(a) == 1
    assert len(json.loads((tmp_path / "o/_state.json").read_text())["DEADUSDT"]["refused"]) == 1
    bad["on"] = False
    assert K.main(a) == 0 and len(pd.read_parquet(tmp_path / "o/DEADUSDT_1m.parquet")) == 3 * 1440
