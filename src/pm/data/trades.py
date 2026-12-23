"""Tick trades -> 1-minute bars with signed flow. Works for Bybit and Binance archives.

Input columns: time (UTC), price, size, side (+1 taker buy, -1 taker sell).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

COLUMNS = ("open", "high", "low", "close", "volume", "buy_volume", "sell_volume",
           "notional", "trades", "vwap")


def trades_to_1m(t: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ticks into minute bars labelled by minute start; minutes without trades are absent."""
    if t.empty:
        return pd.DataFrame(columns=COLUMNS, index=pd.DatetimeIndex([], tz="UTC", name="time"))
    t = t.sort_values("time", kind="stable")
    price = t["price"].to_numpy(float)
    size = t["size"].to_numpy(float)
    side = t["side"].to_numpy()
    if not np.isin(side, (1, -1)).all():
        raise ValueError("side must be +1 (taker buy) or -1 (taker sell)")
    minute = pd.DatetimeIndex(t["time"]).floor("min")
    g = pd.DataFrame({"price": price, "size": size, "buy": np.where(side > 0, size, 0.0),
                      "sell": np.where(side < 0, size, 0.0), "notional": price * size}, index=minute)
    agg = g.groupby(level=0)
    out = pd.DataFrame({
        "open": agg["price"].first(), "high": agg["price"].max(), "low": agg["price"].min(),
        "close": agg["price"].last(), "volume": agg["size"].sum(), "buy_volume": agg["buy"].sum(),
        "sell_volume": agg["sell"].sum(), "notional": agg["notional"].sum(), "trades": agg["size"].count(),
    })
    out["vwap"] = out["notional"] / out["volume"]
    out.index.name = "time"
    return out[list(COLUMNS)]


def read_bybit_trades(path, compression="infer") -> pd.DataFrame:
    """Daily file from public.bybit.com/trading (timestamp in seconds, side Buy/Sell).

    Older files list the newest trade first; they are reversed so that trades sharing a timestamp keep
    their execution order (it decides the open and close of a minute).
    In-memory buffers have no file name: pass compression="gzip" for the raw .csv.gz bytes.
    """
    d = pd.read_csv(path, usecols=["timestamp", "side", "size", "price"], compression=compression)
    if len(d) and d["timestamp"].iloc[0] > d["timestamp"].iloc[-1]:
        d = d.iloc[::-1].reset_index(drop=True)
    return pd.DataFrame({
        "time": pd.to_datetime((d["timestamp"].to_numpy(float) * 1e6).astype("int64"), unit="us", utc=True),
        "price": d["price"].astype(float), "size": d["size"].astype(float),
        "side": np.where(d["side"].to_numpy() == "Buy", 1, -1),
    })


def read_binance_aggtrades(path) -> pd.DataFrame:
    """Daily aggTrades file from data.binance.vision (is_buyer_maker True = taker sell)."""
    d = pd.read_csv(path)
    if "transact_time" not in d.columns:  # old files have no header
        d = pd.read_csv(path, header=None, names=["agg_trade_id", "price", "quantity", "first_trade_id",
                                                 "last_trade_id", "transact_time", "is_buyer_maker"])
    maker = d["is_buyer_maker"].astype(str).str.lower().eq("true").to_numpy()
    return pd.DataFrame({
        "time": pd.to_datetime(d["transact_time"].astype("int64"), unit="ms", utc=True),
        "price": d["price"].astype(float), "size": d["quantity"].astype(float),
        "side": np.where(maker, -1, 1),
    })
