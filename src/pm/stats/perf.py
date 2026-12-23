"""Sharpe ratio, its uncertainty, and its correction for the number of trials.

Per-period quantities (no annualisation) are used inside the PSR/DSR formulas; `periods` converts
to annual figures for display only.
"""

from __future__ import annotations

from math import e, sqrt
from statistics import NormalDist

import numpy as np

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def _clean(r) -> np.ndarray:
    r = np.asarray(r, float)
    return r[np.isfinite(r)]


def _moments(r: np.ndarray) -> tuple[float, float, float]:
    """Per-period Sharpe, skewness, kurtosis (normal = 3)."""
    m, s = r.mean(), r.std(ddof=1)
    if not s > 0:
        return np.nan, np.nan, np.nan
    z = (r - m) / r.std(ddof=0)
    return m / s, float((z**3).mean()), float((z**4).mean())


def sharpe(r, periods: float = 252.0) -> float:
    """Annualised Sharpe of per-period returns (zero risk-free rate)."""
    r = _clean(r)
    if len(r) < 2:
        return np.nan
    return _moments(r)[0] * sqrt(periods)


def sharpe_se(r, periods: float = 252.0) -> float:
    """Standard error of the annualised Sharpe, non-normal returns (Mertens 2002)."""
    r = _clean(r)
    n = len(r)
    sr, g3, g4 = _moments(r)
    if n < 3 or not np.isfinite(sr):
        return np.nan
    return sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12) / (n - 1)) * sqrt(periods)


def probabilistic_sharpe(r, benchmark_annual: float = 0.0, periods: float = 252.0) -> float:
    """P(true Sharpe > benchmark) given the sample (PSR)."""
    r = _clean(r)
    n = len(r)
    sr, g3, g4 = _moments(r)
    if n < 3 or not np.isfinite(sr):
        return np.nan
    b = benchmark_annual / sqrt(periods)
    den = sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr**2, 1e-12))
    return _N.cdf((sr - b) * sqrt(n - 1) / den)


def expected_max_sharpe(n_trials: int, sd_annual: float) -> float:
    """Expected best annualised Sharpe among n_trials strategies with zero true Sharpe.

    sd_annual: standard deviation of the Sharpe ratios across the trials (annualised). With unknown spread,
    use the standard error of one Sharpe estimate, about 1/sqrt(years).
    """
    if n_trials < 2:
        return 0.0
    return sd_annual * ((1 - EULER_GAMMA) * _N.inv_cdf(1 - 1 / n_trials)
                        + EULER_GAMMA * _N.inv_cdf(1 - 1 / (n_trials * e)))


def deflated_sharpe(r, n_trials: int, sd_annual: float | None = None, periods: float = 252.0) -> float:
    """P(true Sharpe > 0) after picking the best of n_trials (DSR). Pass when e.g. > 0.95."""
    r = _clean(r)
    if sd_annual is None:
        sd_annual = sqrt(periods / max(len(r), 1))  # SE of a Sharpe estimate under the null
    return probabilistic_sharpe(r, expected_max_sharpe(n_trials, sd_annual), periods)


def max_drawdown(pnl) -> float:
    """Largest peak-to-trough fall of the cumulative sum of P&L (positive number, same units)."""
    eq = np.cumsum(_clean(pnl))
    if not len(eq):
        return 0.0
    return float((np.maximum.accumulate(np.r_[0.0, eq]) - np.r_[0.0, eq]).max())


def block_bootstrap(r, stat=None, block: int = 20, n_boot: int = 2000, seed: int = 0,
                    ci: float = 0.95) -> tuple[float, float, float]:
    """Moving-block bootstrap of a statistic (default: per-period mean / sd). Returns (estimate, low, high)."""
    r = _clean(r)
    n = len(r)
    if stat is None:
        stat = lambda x: x.mean() / x.std(ddof=1) if x.std(ddof=1) > 0 else np.nan  # noqa: E731
    if n < 2 * block:
        return stat(r), np.nan, np.nan
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)).reshape(n_boot, -1)[:, :n]
    vals = np.array([stat(r[i]) for i in idx])
    a = (1 - ci) / 2
    return stat(r), float(np.nanquantile(vals, a)), float(np.nanquantile(vals, 1 - a))


def summary(daily_pnl, n_trials: int = 1, periods: float = 252.0) -> dict:
    """Standard report for a daily P&L series (calendar days with no trades should be included as zeros)."""
    r = _clean(daily_pnl)
    years = len(r) / periods
    sr = sharpe(r, periods)
    se = sharpe_se(r, periods)
    dd = max_drawdown(r)
    return {
        "days": len(r), "years": years, "total": float(r.sum()), "per_year": float(r.sum() / years) if years else np.nan,
        "sharpe": sr, "sharpe_se": se, "sharpe_lo95": sr - 1.96 * se, "t": sr * sqrt(years) if years else np.nan,
        "psr": probabilistic_sharpe(r, 0.0, periods), "n_trials": n_trials,
        "dsr": deflated_sharpe(r, n_trials, periods=periods) if n_trials > 1 else probabilistic_sharpe(r, 0.0, periods),
        "max_dd": dd, "per_year_to_dd": float(r.sum() / years / dd) if years and dd > 0 else np.nan,
    }
