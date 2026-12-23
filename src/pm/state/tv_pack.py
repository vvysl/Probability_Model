"""
TradingView-style indicator pack (OHLCV only, causal, scale-free).

Everything is a function of bars <= t. Price-like quantities are divided by
ATR(14) (or are ratios / bounded oscillators), so they stay comparable across
years. Indicators that already exist in other packs (RSI, Stochastic, Williams
%R, ROC, MACD, ADX/DI, Bollinger, Keltner, Donchian, Supertrend, VWAP, ATR,
historical vol, gaps, fib, sessions, MTF) are NOT repeated here.

Skipped on purpose (need data we lack, or are drawing / repainting tools):
  advance-decline, open interest, true volume delta / CVD / net / up-down
  volume, technical ratings, price target, moon phases, seasonality, profiles,
  patterns, options, Rob Booker, auto fib / key levels / pitchfork /
  trendlines, zigzag, Williams fractal, pivot-point high/low, RSI divergence
  (all of these need future bars to confirm or an external feed).
Dedup vs the existing catalog: CMF / A-D line (≈ clv_volume_pressure),
Momentum (≈ roc_*), Envelope (≈ dist_sma), Hist. vol, Mass of MA variants of
plain SMA/EMA (dist_sma_*, dist_ema_*).
"""

from __future__ import annotations

import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from pm.state._util import atr14, safe_div
from pm.features.vol import atr, true_range

WARSAW = ZoneInfo("Europe/Warsaw")
_CHUNK = 400_000

TV_PACK_IDS: tuple[str, ...] = (
    # moving averages (distance in ATR)
    "tv_dist_wma_20",
    "tv_dist_hma_21",
    "tv_dist_dema_20",
    "tv_dist_tema_20",
    "tv_dist_vwma_20",
    "tv_dist_lsma_25",
    "tv_dist_alma_20",
    "tv_dist_kama_10",
    "tv_dist_mcginley_14",
    "tv_dist_smma_14",
    "tv_dist_median_20",
    "tv_ma_cross_9_21",
    "tv_ma_cross_50_200",
    "tv_ma_ribbon_width",
    "tv_ma_ribbon_order",
    # oscillators / momentum
    "tv_stochrsi_k",
    "tv_stochrsi_d",
    "tv_connors_rsi",
    "tv_cmo_14",
    "tv_cci_20",
    "tv_cci_6",
    "tv_ao",
    "tv_bop_14",
    "tv_bbtrend",
    "tv_bull_power",
    "tv_bear_power",
    "tv_coppock",
    "tv_dpo_20",
    "tv_fisher_9",
    "tv_kst",
    "tv_kst_minus_sig",
    "tv_pmo",
    "tv_ppo",
    "tv_special_k",
    "tv_rvgi",
    "tv_rvgi_minus_sig",
    "tv_rvi_10",
    "tv_smi",
    "tv_tsi",
    "tv_ergodic_osc",
    "tv_trix_15",
    "tv_ultimate_osc",
    "tv_vortex_diff",
    "tv_vortex_plus",
    # trend / channels / stops
    "tv_aroon_up_25",
    "tv_aroon_down_25",
    "tv_aroon_osc_25",
    "tv_chande_kroll_long",
    "tv_chande_kroll_short",
    "tv_chandelier_long",
    "tv_chandelier_short",
    "tv_vol_stop_dist",
    "tv_vol_stop_dir",
    "tv_psar_dist",
    "tv_psar_dir",
    "tv_ichi_tenkan",
    "tv_ichi_kijun",
    "tv_ichi_tk",
    "tv_ichi_cloud_pos",
    "tv_ichi_cloud_thick",
    "tv_alligator_lips_teeth",
    "tv_alligator_teeth_jaw",
    "tv_alligator_close_jaw",
    "tv_lrc_z_100",
    "tv_lrc_slope_100",
    "tv_trend_corr_14",
    "tv_trend_corr_50",
    "tv_rci_9",
    "tv_rci_26",
    "tv_rci_52",
    "tv_chop_zone_angle",
    "tv_choppiness_14",
    "tv_mass_index_25",
    "tv_ulcer_14",
    # volume
    "tv_mfi_14",
    "tv_obv_frac_60",
    "tv_obv_frac_240",
    "tv_pvt_frac_60",
    "tv_nvi_dev",
    "tv_pvi_dev",
    "tv_chaikin_osc",
    "tv_klinger",
    "tv_klinger_minus_sig",
    "tv_eom_14",
    "tv_force_13",
    "tv_pvo",
    # daily context
    "tv_adr_used",
    "tv_adr_atr",
    "tv_pivot_p_dist",
    "tv_pivot_r1_dist",
    "tv_pivot_s1_dist",
)
assert len(TV_PACK_IDS) == len(set(TV_PACK_IDS))

# Redundancy filter (scripts/filter_tv_pack.py, Spearman |rho| < 0.90 vs alphabet-84
# and vs earlier-kept tv ids; report in configs/tv_pack_filter.json).
TV_PACK_SELECTED_IDS: tuple[str, ...] = (
    "tv_dist_hma_21",
    "tv_dist_dema_20",
    "tv_dist_lsma_25",
    "tv_dist_kama_10",
    "tv_ma_cross_50_200",
    "tv_ma_ribbon_width",
    "tv_ma_ribbon_order",
    "tv_stochrsi_k",
    "tv_connors_rsi",
    "tv_cci_6",
    "tv_bop_14",
    "tv_bbtrend",
    "tv_bull_power",
    "tv_bear_power",
    "tv_coppock",
    "tv_fisher_9",
    "tv_kst_minus_sig",
    "tv_pmo",
    "tv_special_k",
    "tv_rvgi",
    "tv_rvgi_minus_sig",
    "tv_rvi_10",
    "tv_ultimate_osc",
    "tv_vortex_diff",
    "tv_aroon_up_25",
    "tv_aroon_down_25",
    "tv_aroon_osc_25",
    "tv_chandelier_long",
    "tv_chandelier_short",
    "tv_vol_stop_dist",
    "tv_vol_stop_dir",
    "tv_psar_dist",
    "tv_psar_dir",
    "tv_ichi_tenkan",
    "tv_ichi_tk",
    "tv_ichi_cloud_thick",
    "tv_alligator_lips_teeth",
    "tv_lrc_z_100",
    "tv_lrc_slope_100",
    "tv_rci_9",
    "tv_rci_26",
    "tv_rci_52",
    "tv_choppiness_14",
    "tv_mass_index_25",
    "tv_ulcer_14",
    "tv_mfi_14",
    "tv_obv_frac_60",
    "tv_obv_frac_240",
    "tv_pvt_frac_60",
    "tv_nvi_dev",
    "tv_pvi_dev",
    "tv_chaikin_osc",
    "tv_klinger",
    "tv_klinger_minus_sig",
    "tv_eom_14",
    "tv_force_13",
    "tv_pvo",
    "tv_adr_used",
    "tv_adr_atr",
    "tv_pivot_p_dist",
    "tv_pivot_r1_dist",
)
assert set(TV_PACK_SELECTED_IDS) <= set(TV_PACK_IDS)
assert len(TV_PACK_SELECTED_IDS) == 61


# --------------------------------------------------------------------------- #
# primitives (all causal: windows end at t)
# --------------------------------------------------------------------------- #
def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def _rma(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def _conv(x: np.ndarray, w_newest_first: np.ndarray) -> np.ndarray:
    """out[t] = sum_k w[k] * x[t-k]; NaN until a full window exists."""
    n = len(w_newest_first)
    full = np.convolve(x, w_newest_first, mode="full")[: len(x)]
    full[: n - 1] = np.nan
    return full


def _wma(s: pd.Series, n: int) -> pd.Series:
    w = np.arange(n, 0, -1, dtype=float)
    return pd.Series(_conv(s.to_numpy(float), w) / w.sum(), index=s.index)


def _linreg(s: pd.Series, n: int) -> tuple[pd.Series, pd.Series]:
    """Rolling OLS on bar index: (slope per bar, endpoint value at t)."""
    k = np.arange(n, dtype=float)
    w = (n - 1 - k) - (n - 1) / 2.0  # newest-first centred x
    sxx = float(np.sum(w**2))
    slope = pd.Series(_conv(s.to_numpy(float), w) / sxx, index=s.index)
    mean = _sma(s, n)
    end = mean + slope * (n - 1) / 2.0
    return slope, end


def _tr_sum(bars: pd.DataFrame, n: int) -> pd.Series:
    return true_range(bars).rolling(n, min_periods=n).sum()


def _windows_apply(x: np.ndarray, win: int, fn) -> np.ndarray:
    """Chunked sliding-window reduction; fn gets (rows, win) -> (rows,)."""
    n = len(x)
    out = np.full(n, np.nan)
    if n < win:
        return out
    for a in range(0, n - win + 1, _CHUNK):
        b = min(a + _CHUNK, n - win + 1)
        view = sliding_window_view(x[a : b + win - 1], win)
        out[a + win - 1 : b + win - 1] = fn(view)
    return out


def _bars_since_extreme(x: np.ndarray, n: int, *, high: bool) -> np.ndarray:
    """Bars since the highest/lowest value in the last n+1 bars (0 = now)."""

    def fn(v: np.ndarray) -> np.ndarray:
        r = v[:, ::-1]
        idx = np.argmax(r, axis=1) if high else np.argmin(r, axis=1)
        out = idx.astype(float)
        out[np.isnan(v).any(axis=1)] = np.nan
        return out

    return _windows_apply(x, n + 1, fn)


def _pct_rank_prev(x: np.ndarray, n: int) -> np.ndarray:
    """Percent of the previous n values strictly below x[t]."""

    def fn(v: np.ndarray) -> np.ndarray:
        out = 100.0 * np.mean(v[:, :-1] < v[:, -1:], axis=1)
        out[np.isnan(v).any(axis=1)] = np.nan
        return out

    return _windows_apply(x, n + 1, fn)


def _rci(x: np.ndarray, n: int) -> np.ndarray:
    """Rank correlation index (Spearman of price rank vs time), -100..100."""
    t_rank = np.arange(1, n + 1, dtype=float)

    def fn(v: np.ndarray) -> np.ndarray:
        p_rank = np.argsort(np.argsort(v, axis=1), axis=1) + 1.0
        d2 = np.sum((p_rank - t_rank) ** 2, axis=1)
        out = (1.0 - 6.0 * d2 / (n * (n * n - 1.0))) * 100.0
        out[np.isnan(v).any(axis=1)] = np.nan
        return out

    return _windows_apply(x, n, fn)


# --------------------------------------------------------------------------- #
# recursive indicators (explicit forward loops — strictly causal)
# --------------------------------------------------------------------------- #
def _kama(close: np.ndarray, n: int = 10, fast: int = 2, slow: int = 30) -> np.ndarray:
    c = pd.Series(close)
    change = (c - c.shift(n)).abs()
    vol = c.diff().abs().rolling(n, min_periods=n).sum()
    er = (change / vol.where(vol > 0)).to_numpy()
    fs, ss = 2.0 / (fast + 1), 2.0 / (slow + 1)
    sc = (er * (fs - ss) + ss) ** 2
    out = np.full(len(close), np.nan)
    prev = math.nan
    for t in range(len(close)):
        s = sc[t]
        if not np.isfinite(s):
            continue
        prev = close[t] if not np.isfinite(prev) else prev + s * (close[t] - prev)
        out[t] = prev
    return out


def _mcginley(close: np.ndarray, n: int = 14) -> np.ndarray:
    out = np.full(len(close), np.nan)
    md = close[0]
    for t in range(len(close)):
        if t:
            ratio = close[t] / md if md else 1.0
            md = md + (close[t] - md) / (0.6 * n * ratio**4)
        out[t] = md
    out[: 2 * n] = np.nan
    return out


def _psar(h: np.ndarray, l: np.ndarray, af0=0.02, step=0.02, af_max=0.2):
    n = len(h)
    sar = np.full(n, np.nan)
    d = np.full(n, np.nan)
    up = True
    ep = h[0]
    cur = l[0]
    af = af0
    sar[0], d[0] = cur, 1.0
    for t in range(1, n):
        cur = cur + af * (ep - cur)
        if up:
            cur = min(cur, l[t - 1], l[t - 2] if t > 1 else l[t - 1])
            if l[t] < cur:
                up, cur, ep, af = False, ep, l[t], af0
            elif h[t] > ep:
                ep, af = h[t], min(af + step, af_max)
        else:
            cur = max(cur, h[t - 1], h[t - 2] if t > 1 else h[t - 1])
            if h[t] > cur:
                up, cur, ep, af = True, ep, h[t], af0
            elif l[t] < ep:
                ep, af = l[t], min(af + step, af_max)
        sar[t], d[t] = cur, 1.0 if up else -1.0
    sar[:100] = np.nan
    d[:100] = np.nan
    return sar, d


def _volatility_stop(close: np.ndarray, atr_m: np.ndarray):
    n = len(close)
    stop = np.full(n, np.nan)
    dirn = np.full(n, np.nan)
    up = True
    mx = mn = close[0]
    st = close[0]
    for t in range(n):
        a = atr_m[t]
        if not np.isfinite(a):
            continue
        mx = max(mx, close[t])
        mn = min(mn, close[t])
        st = max(st, mx - a) if up else min(st, mn + a)
        prev_up = up
        up = close[t] - st >= 0
        if up != prev_up:
            mx = mn = close[t]
            st = close[t] - a if up else close[t] + a
        stop[t], dirn[t] = st, 1.0 if up else -1.0
    return stop, dirn


def _klinger_vf(h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    n = len(c)
    hlc = h + l + c
    dm = h - l
    vf = np.full(n, np.nan)
    cm = dm[0]
    trend_prev = 1.0
    for t in range(1, n):
        trend = 1.0 if hlc[t] > hlc[t - 1] else -1.0
        cm = cm + dm[t] if trend == trend_prev else dm[t - 1] + dm[t]
        if cm > 0:
            vf[t] = v[t] * abs(2.0 * dm[t] / cm - 1.0) * trend * 100.0
        trend_prev = trend
    return vf


# --------------------------------------------------------------------------- #
def compute_tv_pack(bars: pd.DataFrame) -> pd.DataFrame:
    need = {"open", "high", "low", "close", "volume"}
    if not need.issubset(bars.columns):
        raise ValueError(f"bars must include {sorted(need)}")
    if not isinstance(bars.index, pd.DatetimeIndex):
        raise ValueError("bars index must be DatetimeIndex")

    idx = bars.index
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    l = bars["low"].astype(float)
    c = bars["close"].astype(float)
    v = bars["volume"].astype(float).clip(lower=0.0)
    a = atr14(bars)
    hl2 = (h + l) / 2.0
    hlc3 = (h + l + c) / 3.0
    tr = true_range(bars)
    p: dict[str, pd.Series] = {}

    def nd(x: pd.Series) -> pd.Series:  # ATR-normalised
        return safe_div(x, a)

    # ---- moving averages -------------------------------------------------
    p["tv_dist_wma_20"] = nd(c - _wma(c, 20))
    hma = _wma(2.0 * _wma(c, 10) - _wma(c, 21), int(round(math.sqrt(21))))
    p["tv_dist_hma_21"] = nd(c - hma)
    e1 = _ema(c, 20)
    e2 = _ema(e1, 20)
    e3 = _ema(e2, 20)
    p["tv_dist_dema_20"] = nd(c - (2 * e1 - e2))
    p["tv_dist_tema_20"] = nd(c - (3 * e1 - 3 * e2 + e3))
    vs = v.rolling(20, min_periods=20).sum()
    p["tv_dist_vwma_20"] = nd(c - (c * v).rolling(20, min_periods=20).sum() / vs.where(vs > 0))
    _, ls = _linreg(c, 25)
    p["tv_dist_lsma_25"] = nd(c - ls)
    m_ = int(0.85 * 19)
    s_ = 20 / 6.0
    wi = np.exp(-((np.arange(20) - m_) ** 2) / (2 * s_ * s_))
    wi /= wi.sum()
    alma = pd.Series(_conv(c.to_numpy(float), wi[::-1].copy()), index=idx)
    p["tv_dist_alma_20"] = nd(c - alma)
    p["tv_dist_kama_10"] = nd(c - pd.Series(_kama(c.to_numpy(float)), index=idx))
    p["tv_dist_mcginley_14"] = nd(c - pd.Series(_mcginley(c.to_numpy(float)), index=idx))
    p["tv_dist_smma_14"] = nd(c - _rma(c, 14))
    p["tv_dist_median_20"] = nd(c - c.rolling(20, min_periods=20).median())
    p["tv_ma_cross_9_21"] = nd(_ema(c, 9) - _ema(c, 21))
    p["tv_ma_cross_50_200"] = nd(_sma(c, 50) - _sma(c, 200))
    ribbon = pd.concat([_ema(c, n) for n in (5, 10, 20, 30, 50, 100)], axis=1)
    p["tv_ma_ribbon_width"] = nd(ribbon.max(axis=1) - ribbon.min(axis=1))
    # +1 = fully stacked bullish (fast above slow), -1 = fully bearish
    order = np.zeros(len(c))
    cols = ribbon.to_numpy(float)
    for i in range(cols.shape[1] - 1):
        order += np.sign(cols[:, i] - cols[:, i + 1])
    p["tv_ma_ribbon_order"] = pd.Series(order / (cols.shape[1] - 1), index=idx).where(
        ribbon.notna().all(axis=1)
    )

    # ---- oscillators -----------------------------------------------------
    ch = c.diff()
    au = _rma(ch.clip(lower=0.0), 14)
    ad = _rma((-ch).clip(lower=0.0), 14)
    rsi = 100.0 - 100.0 / (1.0 + safe_div(au, ad))
    rsi = rsi.where(ad != 0, 100.0).where(au.notna())
    lo14, hi14 = rsi.rolling(14, min_periods=14).min(), rsi.rolling(14, min_periods=14).max()
    srsi = 100.0 * safe_div(rsi - lo14, hi14 - lo14)
    k = _sma(srsi, 3)
    p["tv_stochrsi_k"] = k
    p["tv_stochrsi_d"] = _sma(k, 3)

    def _rsi_n(x: pd.Series, n: int) -> pd.Series:
        d = x.diff()
        u, dn = _rma(d.clip(lower=0.0), n), _rma((-d).clip(lower=0.0), n)
        r = 100.0 - 100.0 / (1.0 + safe_div(u, dn))
        return r.where(dn != 0, 100.0).where(u.notna())

    sgn = np.sign(ch.to_numpy(float))
    streak = np.zeros(len(c))
    for t in range(1, len(c)):
        s_t = sgn[t]
        if s_t == 0 or not np.isfinite(s_t):
            streak[t] = 0.0
        elif s_t > 0:
            streak[t] = streak[t - 1] + 1.0 if streak[t - 1] > 0 else 1.0
        else:
            streak[t] = streak[t - 1] - 1.0 if streak[t - 1] < 0 else -1.0
    roc1 = (c / c.shift(1) - 1.0) * 100.0
    prk = pd.Series(_pct_rank_prev(roc1.to_numpy(float), 100), index=idx)
    p["tv_connors_rsi"] = (_rsi_n(c, 3) + _rsi_n(pd.Series(streak, index=idx), 2) + prk) / 3.0

    up_s = ch.clip(lower=0.0).rolling(14, min_periods=14).sum()
    dn_s = (-ch).clip(lower=0.0).rolling(14, min_periods=14).sum()
    p["tv_cmo_14"] = 100.0 * safe_div(up_s - dn_s, up_s + dn_s)

    def _cci(n: int) -> pd.Series:
        m = _sma(hlc3, n)
        md = (hlc3 - m).abs().rolling(n, min_periods=n).mean()
        return safe_div(hlc3 - m, 0.015 * md)

    p["tv_cci_20"] = _cci(20)
    p["tv_cci_6"] = _cci(6)
    p["tv_ao"] = nd(_sma(hl2, 5) - _sma(hl2, 34))
    p["tv_bop_14"] = _sma(safe_div(c - o, h - l), 14)

    def _bb(n: int):
        m = _sma(c, n)
        sd = c.rolling(n, min_periods=n).std(ddof=0)
        return m, m + 2 * sd, m - 2 * sd

    ms, us, ls_ = _bb(20)
    ml, ul, ll = _bb(50)
    p["tv_bbtrend"] = safe_div((ls_ - ll).abs() - (us - ul).abs(), ms) * 100.0
    e13 = _ema(c, 13)
    p["tv_bull_power"] = nd(h - e13)
    p["tv_bear_power"] = nd(l - e13)
    roc = lambda n: (c / c.shift(n) - 1.0) * 100.0  # noqa: E731
    p["tv_coppock"] = _wma(roc(14) + roc(11), 10)
    p["tv_dpo_20"] = nd(c - _sma(c, 20).shift(11))
    hh9, ll9 = h.rolling(9, min_periods=9).max(), l.rolling(9, min_periods=9).min()
    val = np.zeros(len(c))
    fish = np.full(len(c), np.nan)
    x_arr = (safe_div(hl2 - ll9, hh9 - ll9) - 0.5).to_numpy(float)
    fprev = 0.0
    for t in range(len(c)):
        if not np.isfinite(x_arr[t]):
            continue
        prev_v = val[t - 1] if t else 0.0
        vt = 0.66 * 2.0 * x_arr[t] + 0.67 * prev_v
        vt = max(min(vt, 0.999), -0.999)
        val[t] = vt
        fprev = 0.5 * math.log((1 + vt) / (1 - vt)) + 0.5 * fprev
        fish[t] = fprev
    p["tv_fisher_9"] = pd.Series(fish, index=idx)

    kst = (
        _sma(roc(10), 10) * 1
        + _sma(roc(15), 10) * 2
        + _sma(roc(20), 10) * 3
        + _sma(roc(30), 15) * 4
    )
    p["tv_kst"] = kst
    p["tv_kst_minus_sig"] = kst - _sma(kst, 9)
    # PMO (DecisionPoint): double custom-EMA of 1-bar ROC
    r1 = roc(1)
    pmo = (r1.ewm(alpha=2.0 / 35, adjust=False, min_periods=35).mean() * 10.0).ewm(
        alpha=2.0 / 20, adjust=False, min_periods=20
    ).mean()
    p["tv_pmo"] = pmo
    p["tv_ppo"] = safe_div(_ema(c, 12) - _ema(c, 26), _ema(c, 26)) * 100.0

    sk = pd.Series(0.0, index=idx)
    for rl, sl, w in zip(
        (10, 15, 20, 30, 50, 65, 75, 100, 130, 195, 265, 390),
        (10, 10, 10, 15, 50, 65, 75, 100, 130, 130, 130, 195),
        (1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4),
    ):
        sk = sk + w * _sma(roc(rl), sl)
    p["tv_special_k"] = sk

    co = c - o
    hl = h - l
    num = (co + 2 * co.shift(1) + 2 * co.shift(2) + co.shift(3)) / 6.0
    den = (hl + 2 * hl.shift(1) + 2 * hl.shift(2) + hl.shift(3)) / 6.0
    rvgi = _sma(num, 10) / _sma(den, 10).where(_sma(den, 10) > 0)
    sig = (rvgi + 2 * rvgi.shift(1) + 2 * rvgi.shift(2) + rvgi.shift(3)) / 6.0
    p["tv_rvgi"] = rvgi
    p["tv_rvgi_minus_sig"] = rvgi - sig

    sd10 = c.rolling(10, min_periods=10).std(ddof=0)
    upv = _ema(sd10.where(ch > 0, 0.0).where(sd10.notna()), 14)
    dnv = _ema(sd10.where(ch <= 0, 0.0).where(sd10.notna()), 14)
    p["tv_rvi_10"] = 100.0 * safe_div(upv, upv + dnv)

    hh10, ll10 = h.rolling(10, min_periods=10).max(), l.rolling(10, min_periods=10).min()
    rel = c - (hh10 + ll10) / 2.0
    rng2 = hh10 - ll10
    smi_n = _ema(_ema(rel, 3), 3)
    smi_d = _ema(_ema(rng2, 3), 3) / 2.0
    p["tv_smi"] = 100.0 * safe_div(smi_n, smi_d)

    def _tsi(long: int, short: int) -> pd.Series:
        m = c.diff()
        return 100.0 * safe_div(_ema(_ema(m, long), short), _ema(_ema(m.abs(), long), short))

    p["tv_tsi"] = _tsi(25, 13)
    erg = _tsi(20, 5)
    p["tv_ergodic_osc"] = erg - _ema(erg, 5)
    t1 = _ema(_ema(_ema(np.log(c), 15), 15), 15)
    p["tv_trix_15"] = 10000.0 * t1.diff()

    pc = c.shift(1)
    bp = c - np.minimum(l, pc)
    trr = np.maximum(h, pc) - np.minimum(l, pc)

    def _avg(n: int) -> pd.Series:
        return safe_div(bp.rolling(n, min_periods=n).sum(), trr.rolling(n, min_periods=n).sum())

    p["tv_ultimate_osc"] = 100.0 * (4 * _avg(7) + 2 * _avg(14) + _avg(28)) / 7.0
    vmp = (h - l.shift(1)).abs().rolling(14, min_periods=14).sum()
    vmm = (l - h.shift(1)).abs().rolling(14, min_periods=14).sum()
    trs14 = tr.rolling(14, min_periods=14).sum()
    vip, vim = safe_div(vmp, trs14), safe_div(vmm, trs14)
    p["tv_vortex_plus"] = vip
    p["tv_vortex_diff"] = vip - vim

    # ---- trend / channels / stops -----------------------------------------
    h_arr, l_arr, c_arr = h.to_numpy(float), l.to_numpy(float), c.to_numpy(float)
    since_h = _bars_since_extreme(h_arr, 25, high=True)
    since_l = _bars_since_extreme(l_arr, 25, high=False)
    au_ = pd.Series(100.0 * (25 - since_h) / 25.0, index=idx)
    ad_ = pd.Series(100.0 * (25 - since_l) / 25.0, index=idx)
    p["tv_aroon_up_25"] = au_
    p["tv_aroon_down_25"] = ad_
    p["tv_aroon_osc_25"] = au_ - ad_

    a10 = _rma(tr, 10)
    fhs = h.rolling(10, min_periods=10).max() - 1.0 * a10
    fls = l.rolling(10, min_periods=10).min() + 1.0 * a10
    p["tv_chande_kroll_short"] = nd(c - fhs.rolling(9, min_periods=9).max())
    p["tv_chande_kroll_long"] = nd(c - fls.rolling(9, min_periods=9).min())
    a22 = _rma(tr, 22)
    p["tv_chandelier_long"] = nd(c - (h.rolling(22, min_periods=22).max() - 3 * a22))
    p["tv_chandelier_short"] = nd(c - (l.rolling(22, min_periods=22).min() + 3 * a22))

    a20 = atr(bars, period=20).to_numpy(float) * 2.0
    vstop, vdir = _volatility_stop(c_arr, a20)
    p["tv_vol_stop_dist"] = nd(c - pd.Series(vstop, index=idx))
    p["tv_vol_stop_dir"] = pd.Series(vdir, index=idx)
    sar, sdir = _psar(h_arr, l_arr)
    p["tv_psar_dist"] = nd(c - pd.Series(sar, index=idx))
    p["tv_psar_dir"] = pd.Series(sdir, index=idx)

    def _mid(n: int) -> pd.Series:
        return (h.rolling(n, min_periods=n).max() + l.rolling(n, min_periods=n).min()) / 2.0

    tenkan, kijun = _mid(9), _mid(26)
    # cloud at t is the span computed 26 bars ago (standard Ichimoku plot shift)
    span_a = ((tenkan + kijun) / 2.0).shift(26)
    span_b = _mid(52).shift(26)
    top, bot = np.maximum(span_a, span_b), np.minimum(span_a, span_b)
    p["tv_ichi_tenkan"] = nd(c - tenkan)
    p["tv_ichi_kijun"] = nd(c - kijun)
    p["tv_ichi_tk"] = nd(tenkan - kijun)
    thick = top - bot
    p["tv_ichi_cloud_pos"] = pd.Series(
        np.where(c > top, (c - top), np.where(c < bot, (c - bot), 0.0)), index=idx
    ).where(top.notna()) / a.where(a > 0)
    p["tv_ichi_cloud_thick"] = nd(thick)

    jaw, teeth, lips = _rma(hl2, 13).shift(8), _rma(hl2, 8).shift(5), _rma(hl2, 5).shift(3)
    p["tv_alligator_lips_teeth"] = nd(lips - teeth)
    p["tv_alligator_teeth_jaw"] = nd(teeth - jaw)
    p["tv_alligator_close_jaw"] = nd(c - jaw)

    slope, end = _linreg(c, 100)
    var_y = c.rolling(100, min_periods=100).var(ddof=0)
    var_x = (100.0**2 - 1.0) / 12.0
    resid = np.sqrt((var_y - slope**2 * var_x).clip(lower=0.0))
    p["tv_lrc_z_100"] = safe_div(c - end, resid)
    p["tv_lrc_slope_100"] = nd(slope)
    pos = pd.Series(np.arange(len(c), dtype=float), index=idx)
    p["tv_trend_corr_14"] = c.rolling(14, min_periods=14).corr(pos)
    p["tv_trend_corr_50"] = c.rolling(50, min_periods=50).corr(pos)
    for n in (9, 26, 52):
        p[f"tv_rci_{n}"] = pd.Series(_rci(c_arr, n), index=idx)

    e34 = _ema(c, 34)
    p["tv_chop_zone_angle"] = np.degrees(np.arctan(nd(e34.diff())))
    rng14 = h.rolling(14, min_periods=14).max() - l.rolling(14, min_periods=14).min()
    p["tv_choppiness_14"] = 100.0 * np.log10(safe_div(trs14, rng14)) / math.log10(14)
    hl_e = _ema(h - l, 9)
    p["tv_mass_index_25"] = safe_div(hl_e, _ema(hl_e, 9)).rolling(25, min_periods=25).sum()
    dd = 100.0 * (c - c.rolling(14, min_periods=14).max()) / c.rolling(14, min_periods=14).max()
    p["tv_ulcer_14"] = np.sqrt((dd**2).rolling(14, min_periods=14).mean())

    # ---- volume ------------------------------------------------------------
    rmf = hlc3 * v
    pos_mf = rmf.where(hlc3 > hlc3.shift(1), 0.0).rolling(14, min_periods=14).sum()
    neg_mf = rmf.where(hlc3 < hlc3.shift(1), 0.0).rolling(14, min_periods=14).sum()
    p["tv_mfi_14"] = 100.0 * safe_div(pos_mf, pos_mf + neg_mf)
    sv = np.sign(ch).fillna(0.0) * v
    for n in (60, 240):
        den_v = v.rolling(n, min_periods=n).sum()
        p[f"tv_obv_frac_{n}"] = safe_div(sv.rolling(n, min_periods=n).sum(), den_v)
    ret1 = c / c.shift(1) - 1.0
    p["tv_pvt_frac_60"] = safe_div(
        (ret1 * v).rolling(60, min_periods=60).sum(), v.rolling(60, min_periods=60).sum()
    ) / (ret1.abs().rolling(60, min_periods=60).mean().where(lambda x: x > 0))
    vch = v.diff()
    lr = np.log1p(ret1.fillna(0.0))
    nvi = np.exp(lr.where(vch < 0, 0.0).cumsum())
    pvi = np.exp(lr.where(vch > 0, 0.0).cumsum())
    p["tv_nvi_dev"] = nvi / _ema(nvi, 255) - 1.0
    p["tv_pvi_dev"] = pvi / _ema(pvi, 255) - 1.0
    clv = safe_div(2.0 * c - h - l, h - l).fillna(0.0)
    adl_flow = clv * v
    vn = _ema(v, 10).where(lambda x: x > 0)
    # EMA of cumulative A/D == cumulative of EMA, so diff of EMAs works on
    # the *flow* path: osc_t = sum_k (alpha3_k - alpha10_k) * adl, computed
    # via the level-free identity below.
    adl = adl_flow.cumsum()
    p["tv_chaikin_osc"] = (_ema(adl, 3) - _ema(adl, 10)) / vn
    vf = pd.Series(_klinger_vf(h_arr, l_arr, c_arr, v.to_numpy(float)), index=idx)
    kvo = _ema(vf, 34) - _ema(vf, 55)
    kn = (_ema(v, 55) * 100.0).where(lambda x: x > 0)
    p["tv_klinger"] = kvo / kn
    p["tv_klinger_minus_sig"] = (kvo - _ema(kvo, 13)) / kn
    vrel = v / _sma(v, 240).where(lambda x: x > 0)
    box = safe_div(vrel, h - l)
    p["tv_eom_14"] = nd(_sma(((h + l) / 2.0 - (h.shift(1) + l.shift(1)) / 2.0) * box, 14))
    p["tv_force_13"] = _ema(ch * v, 13) / (a * _sma(v, 240)).where(lambda x: x > 0)
    p["tv_pvo"] = safe_div(_ema(v, 12) - _ema(v, 26), _ema(v, 26)) * 100.0

    # ---- daily context (Warsaw day, same calendar as the alphabet) ----------
    dkey = pd.Series(idx.tz_convert(WARSAW).normalize(), index=idx)
    g = pd.DataFrame({"h": h, "l": l, "c": c, "k": dkey.to_numpy()})
    daily = g.groupby("k").agg(h=("h", "max"), l=("l", "min"), c=("c", "last"))
    prev = daily.shift(1)
    adr = (daily["h"] - daily["l"]).rolling(14, min_periods=5).mean().shift(1)
    run_hi = g.groupby("k")["h"].cummax()
    run_lo = g.groupby("k")["l"].cummin()
    adr_b = adr.reindex(dkey.to_numpy()).to_numpy()
    adr_s = pd.Series(adr_b, index=idx)
    p["tv_adr_used"] = (run_hi - run_lo) / adr_s.where(adr_s > 0)
    p["tv_adr_atr"] = adr_s / a.where(a > 0)
    ph = prev["h"].reindex(dkey.to_numpy()).to_numpy()
    pl = prev["l"].reindex(dkey.to_numpy()).to_numpy()
    pcl = prev["c"].reindex(dkey.to_numpy()).to_numpy()
    pivot = pd.Series((ph + pl + pcl) / 3.0, index=idx)
    p["tv_pivot_p_dist"] = nd(c - pivot)
    p["tv_pivot_r1_dist"] = nd(c - (2.0 * pivot - pd.Series(pl, index=idx)))
    p["tv_pivot_s1_dist"] = nd(c - (2.0 * pivot - pd.Series(ph, index=idx)))

    out = pd.DataFrame(p, index=idx)
    missing = [i for i in TV_PACK_IDS if i not in out.columns]
    extra = [i for i in out.columns if i not in TV_PACK_IDS]
    if missing or extra:
        raise RuntimeError(f"tv_pack id mismatch: missing={missing} extra={extra}")
    out = out[list(TV_PACK_IDS)].astype(float)
    return out.replace([np.inf, -np.inf], np.nan)


class _TvPackVar:
    def __init__(self, feature_id: str) -> None:
        self._id = feature_id

    @property
    def id(self) -> str:
        return self._id

    def compute(self, bars: pd.DataFrame) -> pd.Series:
        return compute_tv_pack(bars)[self._id].rename(self._id)


def default_tv_pack_vars() -> list[_TvPackVar]:
    return [_TvPackVar(fid) for fid in TV_PACK_IDS]
