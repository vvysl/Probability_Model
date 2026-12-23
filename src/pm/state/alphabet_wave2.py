"""
Alphabet wave-2 continuous state — reconstructed for alphabet-84 handoff.

Reimplemented in-repo from Quanqora KEEP / Expansion C *formulas* (no package
import). Feature cardinality target: 41 ids so that
V1(30) + wave-1(13) + wave-2(41) = 84.

**Provenance risk:** the original PM alphabet-84 source was not on any git tip,
branch, or store artifact. This list is a best-effort reconstruction; ids and
windows may differ from any unpushed local Mac tree the architect still holds.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pandas as pd

from pm.state import alphabet_params as P
from pm.state.session_clock import (
    M_LONDON,
    M_OFF,
    M_OVERLAP,
    M_US,
    SESSION_TZ_NAME,
)
from pm.features.vol import atr

WAVE2_STATE_IDS: tuple[str, ...] = (
    "atr_slope",
    "autocorr_1",
    "body_range",
    "clv",
    "ret_kurt",
    "signed_ret_atr_slow",
    "sma_dist_atr",
    "volume_trend",
    "vol_price_corr",
    "wick_imbalance",
    "htf_signed_ret_atr",
    "yang_zhang_rv",
    "hurst_proxy",
    "roll_spread_proxy",
    "vpin_bvc_proxy",
    "downside_semivariance",
    "upside_semivariance",
    "rv_short_long_ratio",
    "vol_of_vol",
    "variance_ratio",
    "kaufman_er",
    "opening_range_position",
    "opening_range_width_atr",
    "prior_day_high_dist_atr",
    "prior_day_low_dist_atr",
    "overnight_return_atr",
    "overnight_range_atr",
    "overnight_volume_share",
    "gap_fill_fraction",
    "pullback_depth_atr",
    "trend_slope_atr",
    "trend_fit_r2",
    "trend_age_bars",
    "fib_retracement_pos",
    "fib_nearest_dist_atr",
    "breakout_distance_atr",
    "rolling_range_width_atr",
    "tod_volume_surprise",
    "volume_burst_rate",
    "jump_intensity_proxy",
    "multi_lag_autocorr",
)

assert len(WAVE2_STATE_IDS) == 41


def _local_mins(index: pd.DatetimeIndex) -> np.ndarray:
    if index.tz is None:
        local = index.tz_localize("UTC").tz_convert(SESSION_TZ_NAME)
    else:
        local = index.tz_convert(SESSION_TZ_NAME)
    return (local.hour * 60 + local.minute).to_numpy(dtype=int)


def _session_ids_from_mins(mins: np.ndarray) -> np.ndarray:
    out = np.empty(len(mins), dtype=object)
    m = mins % (24 * 60)
    out[:] = "us"
    out[m >= M_OFF] = "off_session"
    out[m < M_LONDON] = "asia"
    out[(m >= M_LONDON) & (m < M_OVERLAP)] = "london"
    out[(m >= M_OVERLAP) & (m < M_US)] = "overlap"
    return out


def _rolling_autocorr(x: np.ndarray, window: int, lag: int = 1) -> np.ndarray:
    n = len(x)
    out = np.full(n, np.nan)
    s = pd.Series(x)
    for i in range(window - 1, n):
        w = s.iloc[i - window + 1 : i + 1].to_numpy(dtype=float)
        if lag >= len(w):
            continue
        a = w[lag:]
        b = w[:-lag]
        mask = np.isfinite(a) & np.isfinite(b)
        if mask.sum() < max(8, window // 4):
            continue
        a = a[mask]
        b = b[mask]
        if a.std() < 1e-18 or b.std() < 1e-18:
            continue
        out[i] = float(np.corrcoef(a, b)[0, 1])
    return out


def _rolling_linreg(y: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (slope_per_bar, r2) for close vs time index on rolling window."""
    n = len(y)
    slope = np.full(n, np.nan)
    r2 = np.full(n, np.nan)
    x = np.arange(window, dtype=float)
    x = x - x.mean()
    ssx = float(np.dot(x, x))
    if ssx <= 0:
        return slope, r2
    for i in range(window - 1, n):
        yy = y[i - window + 1 : i + 1]
        if not np.isfinite(yy).all():
            continue
        yc = yy - yy.mean()
        beta = float(np.dot(x, yc) / ssx)
        yhat = beta * x
        sst = float(np.dot(yc, yc))
        sse = float(np.dot(yc - yhat, yc - yhat))
        slope[i] = beta
        r2[i] = 1.0 - sse / sst if sst > 1e-18 else np.nan
    return slope, r2


def compute_alphabet_wave2(bars: pd.DataFrame) -> pd.DataFrame:
    """Return DataFrame with WAVE2_STATE_IDS columns, causal, aligned to bars."""
    n = len(bars)
    idx = bars.index if isinstance(bars.index, pd.DatetimeIndex) else pd.DatetimeIndex(bars.index)
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)
    v = bars["volume"].to_numpy(dtype=float)

    atr14 = atr(bars, period=P.ATR_N).to_numpy(dtype=float)
    out: dict[str, np.ndarray] = {
        fid: np.full(n, np.nan, dtype=float) for fid in WAVE2_STATE_IDS
    }

    # --- simple OHLC anatomy ---
    rng = h - low
    body = np.abs(c - o)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - low
    with np.errstate(divide="ignore", invalid="ignore"):
        clv = np.where(rng > 0, (2.0 * c - h - low) / rng, 0.0)
        body_frac = np.where(rng > 0, body / rng, np.nan)
        wick_imb = np.where(rng > 0, (upper - lower) / rng, np.nan)
    out["clv"] = clv
    out["body_range"] = (
        pd.Series(body_frac).rolling(P.W_BAR_ANATOMY, min_periods=P.W_BAR_ANATOMY).mean().to_numpy()
    )
    out["wick_imbalance"] = (
        pd.Series(wick_imb).rolling(P.W_BAR_ANATOMY, min_periods=P.W_BAR_ANATOMY).mean().to_numpy()
    )

    # --- returns / vol ---
    log_c = np.log(np.maximum(c, 1e-18))
    rets = np.diff(log_c, prepend=np.nan)
    out["ret_kurt"] = (
        pd.Series(rets).rolling(P.W_SKEW, min_periods=P.W_SKEW).kurt().to_numpy()
    )
    out["autocorr_1"] = _rolling_autocorr(rets, P.W_AUTOCORR, lag=1)

    multi = []
    for lag in P.AUTOCORR_LAGS:
        multi.append(_rolling_autocorr(rets, P.W_AUTOCORR, lag=lag))
    stacked = np.vstack(multi)
    with np.errstate(invalid="ignore", divide="ignore"):
        finite = np.isfinite(stacked)
        dens = finite.sum(axis=0)
        summed = np.where(finite, stacked, 0.0).sum(axis=0)
        out["multi_lag_autocorr"] = np.where(dens > 0, summed / dens, np.nan)

    hs = P.H_RET_SLOW
    srs = np.full(n, np.nan)
    srs[hs:] = (c[hs:] - c[:-hs]) / atr14[hs:]
    srs = np.where((atr14 > 0) & np.isfinite(atr14), srs, np.nan)
    out["signed_ret_atr_slow"] = srs

    n_slope = P.N_ATR_SLOPE
    aslope = np.full(n, np.nan)
    aslope[n_slope:] = atr14[n_slope:] / atr14[:-n_slope]
    out["atr_slope"] = np.where(
        (atr14 > 0) & np.isfinite(atr14) & np.isfinite(aslope), aslope, np.nan
    )

    sma = pd.Series(c).rolling(P.N_MA, min_periods=P.N_MA).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["sma_dist_atr"] = np.where(
            (atr14 > 0) & np.isfinite(atr14) & np.isfinite(sma),
            (c - sma) / atr14,
            np.nan,
        )

    v_s = pd.Series(v).rolling(P.K_SHORT, min_periods=P.K_SHORT).mean().to_numpy()
    v_l = pd.Series(v).rolling(P.K_LONG, min_periods=P.K_LONG).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["volume_trend"] = np.where(v_l > 0, v_s / v_l, np.nan)

    d_c = np.diff(c, prepend=np.nan)
    out["vol_price_corr"] = (
        pd.Series(d_c)
        .rolling(P.W_CORR, min_periods=max(8, P.W_CORR // 2))
        .corr(pd.Series(v))
        .to_numpy()
    )

    # Kaufman ER
    er = np.full(n, np.nan)
    ner = P.N_ER
    for i in range(ner, n):
        direction = abs(c[i] - c[i - ner])
        volatility = np.sum(np.abs(np.diff(c[i - ner : i + 1])))
        er[i] = direction / volatility if volatility > 1e-18 else np.nan
    out["kaufman_er"] = er

    # HTF bucket return / ATR
    htf = P.H_HTF
    bucket_close = np.full(n, np.nan)
    bucket_atr = np.full(n, np.nan)
    # last closed bucket ending at k*htf-1
    for end in range(htf - 1, n, htf):
        start = end - htf + 1
        seg = c[start : end + 1]
        hi = h[start : end + 1]
        lo = low[start : end + 1]
        # Wilder-ish range mean as bucket ATR proxy
        tr = np.maximum(hi - lo, 1e-12)
        b_atr = float(np.mean(tr))
        b_ret = float(seg[-1] - seg[0])
        # hold until next bucket close
        hold_end = min(n, end + htf)
        bucket_close[end:hold_end] = b_ret
        bucket_atr[end:hold_end] = b_atr
    with np.errstate(divide="ignore", invalid="ignore"):
        out["htf_signed_ret_atr"] = np.where(
            bucket_atr > 0, bucket_close / bucket_atr, np.nan
        )

    # Yang-Zhang-ish / ATR (OHLC vol proxy)
    log_ho = np.log(np.maximum(h / np.maximum(o, 1e-18), 1e-18))
    log_lo = np.log(np.maximum(low / np.maximum(o, 1e-18), 1e-18))
    log_co = np.log(np.maximum(c / np.maximum(o, 1e-18), 1e-18))
    log_oc = np.log(np.maximum(o / np.maximum(np.roll(c, 1), 1e-18), 1e-18))
    log_oc[0] = np.nan
    rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    yz_var = (
        pd.Series(log_oc).rolling(P.W_YZ, min_periods=P.W_YZ).var().to_numpy()
        + pd.Series(rs).rolling(P.W_YZ, min_periods=P.W_YZ).mean().to_numpy()
    )
    with np.errstate(invalid="ignore"):
        yz_sig = np.sqrt(np.maximum(yz_var, 0.0))
        out["yang_zhang_rv"] = np.where(
            (atr14 > 0) & np.isfinite(atr14) & np.isfinite(yz_sig),
            (yz_sig * np.where(c > 0, c, np.nan)) / atr14,
            np.nan,
        )

    # Hurst R/S proxy
    hurst = np.full(n, np.nan)
    wh = P.W_HURST
    for i in range(wh - 1, n):
        w = rets[i - wh + 1 : i + 1]
        w = w[np.isfinite(w)]
        if len(w) < wh // 2:
            continue
        y = np.cumsum(w - w.mean())
        r = y.max() - y.min()
        s = w.std()
        if s < 1e-18 or r <= 0:
            continue
        hurst[i] = math.log(r / s) / math.log(len(w))
    out["hurst_proxy"] = hurst

    # Roll spread proxy: 2*sqrt(-cov(r_t, r_{t-1})) if cov<0 else 0
    roll = np.full(n, np.nan)
    wr = P.W_ROLL
    for i in range(wr, n):
        w = rets[i - wr + 1 : i + 1]
        if not np.isfinite(w).all():
            continue
        a = w[1:]
        b = w[:-1]
        cov = float(np.cov(a, b)[0, 1])
        roll[i] = 2.0 * math.sqrt(-cov) if cov < 0 else 0.0
    out["roll_spread_proxy"] = roll

    # VPIN-BVC proxy: bulk volume classification
    signed_v = np.where(c > o, v, np.where(c < o, -v, 0.0))
    buy = np.where(signed_v > 0, signed_v, 0.0)
    sell = np.where(signed_v < 0, -signed_v, 0.0)
    buy_s = pd.Series(buy).rolling(P.W_VPIN, min_periods=P.W_VPIN).sum().to_numpy()
    sell_s = pd.Series(sell).rolling(P.W_VPIN, min_periods=P.W_VPIN).sum().to_numpy()
    tot = buy_s + sell_s
    with np.errstate(divide="ignore", invalid="ignore"):
        out["vpin_bvc_proxy"] = np.where(tot > 0, np.abs(buy_s - sell_s) / tot, np.nan)

    # Semi-variance
    pos = np.where(np.isfinite(rets) & (rets > 0), rets**2, 0.0)
    neg = np.where(np.isfinite(rets) & (rets < 0), rets**2, 0.0)
    out["upside_semivariance"] = (
        pd.Series(pos).rolling(P.W_SEMI, min_periods=P.W_SEMI).mean().to_numpy()
    )
    out["downside_semivariance"] = (
        pd.Series(neg).rolling(P.W_SEMI, min_periods=P.W_SEMI).mean().to_numpy()
    )

    rv_s = pd.Series(rets**2).rolling(P.W_RV_SHORT, min_periods=P.W_RV_SHORT).mean().to_numpy()
    rv_l = pd.Series(rets**2).rolling(P.W_RV_LONG, min_periods=P.W_RV_LONG).mean().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        out["rv_short_long_ratio"] = np.where(rv_l > 0, rv_s / rv_l, np.nan)

    out["vol_of_vol"] = (
        pd.Series(atr14).rolling(P.W_VOV, min_periods=P.W_VOV).std().to_numpy()
    )

    # Variance ratio Lo-MacKinlay style (q-period)
    vr = np.full(n, np.nan)
    q = P.VR_Q
    wvr = P.W_VR
    for i in range(wvr, n):
        w = rets[i - wvr + 1 : i + 1]
        if not np.isfinite(w).all() or len(w) < q * 4:
            continue
        var1 = float(np.var(w, ddof=1))
        rq = w[q - 1 :: 1]  # placeholder; better: sum of q consecutive
        # build non-overlapping q-sums
        n_blocks = len(w) // q
        if n_blocks < 4 or var1 < 1e-18:
            continue
        blocks = w[: n_blocks * q].reshape(n_blocks, q).sum(axis=1)
        varq = float(np.var(blocks, ddof=1))
        vr[i] = varq / (q * var1)
    out["variance_ratio"] = vr

    # Trend slope / R² / age
    slope, r2 = _rolling_linreg(c, P.W_TREND_REG)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["trend_slope_atr"] = np.where(
            (atr14 > 0) & np.isfinite(atr14), slope / atr14, np.nan
        )
    out["trend_fit_r2"] = r2

    age = np.full(n, np.nan)
    sign = np.sign(slope)
    run = 0
    last = 0.0
    for i in range(n):
        if not np.isfinite(sign[i]) or sign[i] == 0:
            run = 0
            last = 0.0
            age[i] = np.nan
            continue
        if sign[i] == last:
            run += 1
        else:
            run = 1
            last = sign[i]
        age[i] = float(min(run, P.W_AGE_LOOKBACK))
    out["trend_age_bars"] = age

    # Swing / fib / pullback
    win = P.W_SWING
    roll_hi = pd.Series(h).rolling(win, min_periods=win).max().to_numpy()
    roll_lo = pd.Series(low).rolling(win, min_periods=win).min().to_numpy()
    span = roll_hi - roll_lo
    with np.errstate(divide="ignore", invalid="ignore"):
        out["fib_retracement_pos"] = np.where(span > 0, (c - roll_lo) / span, 0.5)
        # nearest fib distance / ATR
        nearest = np.full(n, np.nan)
        for i in range(n):
            if not (np.isfinite(span[i]) and span[i] > 0 and atr14[i] > 0):
                continue
            levels = [roll_lo[i] + fl * span[i] for fl in P.FIB_LEVELS]
            nearest[i] = min(abs(c[i] - lv) for lv in levels) / atr14[i]
        out["fib_nearest_dist_atr"] = nearest
        # pullback depth from extreme in direction of slope
        pb = np.full(n, np.nan)
        up_ext = roll_hi
        dn_ext = roll_lo
        pb = np.where(
            sign >= 0,
            np.where((atr14 > 0) & np.isfinite(up_ext), (up_ext - c) / atr14, np.nan),
            np.where((atr14 > 0) & np.isfinite(dn_ext), (c - dn_ext) / atr14, np.nan),
        )
        out["pullback_depth_atr"] = pb

    # Breakout distance vs prior rolling range (exclusive of current bar)
    br = P.W_BREAKOUT_RANGE
    prior_hi = pd.Series(h).shift(1).rolling(br, min_periods=br).max().to_numpy()
    prior_lo = pd.Series(low).shift(1).rolling(br, min_periods=br).min().to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        above = (c - prior_hi) / atr14
        below = (prior_lo - c) / atr14
        out["breakout_distance_atr"] = np.where(
            (atr14 > 0) & np.isfinite(atr14),
            np.where(c > prior_hi, above, np.where(c < prior_lo, -below, 0.0)),
            np.nan,
        )
        rr = prior_hi - prior_lo
        out["rolling_range_width_atr"] = np.where(
            (atr14 > 0) & np.isfinite(atr14) & np.isfinite(rr), rr / atr14, np.nan
        )

    # Session / day / overnight features
    mins = _local_mins(idx)
    sids = _session_ids_from_mins(mins)
    local = idx.tz_convert(SESSION_TZ_NAME) if idx.tz is not None else idx.tz_localize("UTC").tz_convert(SESSION_TZ_NAME)
    day_key = np.array([d.date().isoformat() for d in local], dtype=object)

    # prior day high/low
    day_hi: dict[str, float] = {}
    day_lo: dict[str, float] = {}
    day_open: dict[str, float] = {}
    day_close: dict[str, float] = {}
    day_vol: dict[str, float] = {}
    # accumulate per day first pass
    for i in range(n):
        dk = day_key[i]
        day_hi[dk] = h[i] if dk not in day_hi else max(day_hi[dk], h[i])
        day_lo[dk] = low[i] if dk not in day_lo else min(day_lo[dk], low[i])
        if dk not in day_open:
            day_open[dk] = o[i]
        day_close[dk] = c[i]
        day_vol[dk] = day_vol.get(dk, 0.0) + max(v[i], 0.0)

    unique_days = []
    seen = set()
    for dk in day_key:
        if dk not in seen:
            unique_days.append(dk)
            seen.add(dk)
    prev_day = {unique_days[i]: unique_days[i - 1] for i in range(1, len(unique_days))}

    for i in range(n):
        dk = day_key[i]
        pdk = prev_day.get(dk)
        if pdk is None or not (atr14[i] > 0 and np.isfinite(atr14[i])):
            continue
        out["prior_day_high_dist_atr"][i] = (c[i] - day_hi[pdk]) / atr14[i]
        out["prior_day_low_dist_atr"][i] = (c[i] - day_lo[pdk]) / atr14[i]

    # Opening range (first OR_MINUTES of London)
    # Freeze OR after OR_MINUTES from London open within each calendar day.
    or_hi = np.full(n, np.nan)
    or_lo = np.full(n, np.nan)
    by_day_or: dict[str, list[int]] = defaultdict(list)
    for i in range(n):
        if mins[i] >= M_LONDON:
            by_day_or[day_key[i]].append(i)
    frozen_or: dict[str, tuple[float, float]] = {}
    for dk, idxs in by_day_or.items():
        # bars within OR_MINUTES of London open
        or_idxs = [i for i in idxs if (mins[i] - M_LONDON) < P.OR_MINUTES]
        if not or_idxs:
            continue
        frozen_or[dk] = (float(np.max(h[or_idxs])), float(np.min(low[or_idxs])))
    for i in range(n):
        dk = day_key[i]
        if dk not in frozen_or or (mins[i] - M_LONDON) < P.OR_MINUTES:
            continue
        oh, ol = frozen_or[dk]
        or_hi[i] = oh
        or_lo[i] = ol
        span_or = oh - ol
        if atr14[i] > 0 and np.isfinite(atr14[i]):
            out["opening_range_width_atr"][i] = span_or / atr14[i]
        if span_or > 0:
            out["opening_range_position"][i] = (c[i] - ol) / span_or
        else:
            out["opening_range_position"][i] = 0.5

    # Overnight block: asia+off_session of current day before London
    for dk in unique_days:
        day_idxs = np.flatnonzero(day_key == dk)
        overnight = [i for i in day_idxs if str(sids[i]) in P.OVERNIGHT_SIDS]
        londonish = [i for i in day_idxs if mins[i] >= M_LONDON]
        if not overnight:
            continue
        on_hi = float(np.max(h[overnight]))
        on_lo = float(np.min(low[overnight]))
        on_vol = float(np.sum(np.maximum(v[overnight], 0.0)))
        on_ret = c[overnight[-1]] - o[overnight[0]]
        day_v = day_vol.get(dk, 0.0)
        for i in londonish:
            if atr14[i] > 0 and np.isfinite(atr14[i]):
                out["overnight_return_atr"][i] = on_ret / atr14[i]
                out["overnight_range_atr"][i] = (on_hi - on_lo) / atr14[i]
            if day_v > 0:
                out["overnight_volume_share"][i] = on_vol / day_v

    # Gap fill fraction (session gap from wave1 semantics)
    change = np.empty(n, dtype=bool)
    change[0] = True
    change[1:] = sids[1:] != sids[:-1]
    starts = np.flatnonzero(change)
    ends = np.append(starts[1:], n)
    for a, b in zip(starts.tolist(), ends.tolist()):
        if a == 0 or not (atr14[a] > 0 and np.isfinite(atr14[a])):
            continue
        gap = o[a] - c[a - 1]
        if abs(gap) < 1e-12:
            out["gap_fill_fraction"][a:b] = 0.0
            continue
        # fraction of gap closed toward prev close
        for i in range(a, b):
            if gap > 0:
                # gap up: fill when price trades down toward c[a-1]
                filled = max(0.0, min(1.0, (o[a] - low[a : i + 1].min()) / gap))
            else:
                filled = max(0.0, min(1.0, (h[a : i + 1].max() - o[a]) / (-gap)))
            out["gap_fill_fraction"][i] = filled

    # TOD volume surprise + burst + jump
    tod_bucket = mins // 5  # 5-minute of day
    # historical mean/std per tod bucket from past days only — approximate with expanding
    tod_hist: dict[int, list[float]] = defaultdict(list)
    for i in range(n):
        tb = int(tod_bucket[i])
        past = tod_hist[tb]
        if len(past) >= 5:
            mu = float(np.mean(past[-P.W_TOD_HIST :]))
            sd = float(np.std(past[-P.W_TOD_HIST :]))
            if sd > 1e-12:
                out["tod_volume_surprise"][i] = (v[i] - mu) / sd
            else:
                out["tod_volume_surprise"][i] = 0.0
        tod_hist[tb].append(float(v[i]))

    vz = (
        (pd.Series(v) - pd.Series(v).rolling(P.W_BURST, min_periods=P.W_BURST).mean())
        / pd.Series(v).rolling(P.W_BURST, min_periods=P.W_BURST).std()
    ).to_numpy()
    burst = (vz > P.BURST_Z).astype(float)
    out["volume_burst_rate"] = (
        pd.Series(burst).rolling(P.W_BURST, min_periods=P.W_BURST).mean().to_numpy()
    )

    # jump intensity: fraction of |ret| > JUMP_K * local vol
    local_vol = pd.Series(rets).rolling(P.W_JUMP, min_periods=P.W_JUMP).std().to_numpy()
    jumps = np.where(
        np.isfinite(rets) & np.isfinite(local_vol) & (local_vol > 0),
        (np.abs(rets) > P.JUMP_K * local_vol).astype(float),
        np.nan,
    )
    out["jump_intensity_proxy"] = (
        pd.Series(jumps).rolling(P.W_JUMP, min_periods=P.W_JUMP).mean().to_numpy()
    )

    return pd.DataFrame(out, index=idx)[list(WAVE2_STATE_IDS)]


class _Wave2Var:
    def __init__(self, feature_id: str) -> None:
        self._id = feature_id

    @property
    def id(self) -> str:
        return self._id

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        return compute_alphabet_wave2(bars)[self._id].rename(self._id)


def default_alphabet_wave2_vars() -> list[_Wave2Var]:
    return [_Wave2Var(fid) for fid in WAVE2_STATE_IDS]
