import numpy as np

from pm.stats import (TrialLog, block_bootstrap, deflated_sharpe, expected_max_sharpe, max_drawdown, pbo,
                      probabilistic_sharpe, sharpe, summary)


def test_sharpe_and_psr():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 252 * 4)
    assert abs(sharpe(r) - r.mean() / r.std(ddof=1) * np.sqrt(252)) < 1e-12
    assert 0.5 < probabilistic_sharpe(r) <= 1
    assert probabilistic_sharpe(-r) < 0.5


def test_expected_max_sharpe_known_value():
    assert abs(expected_max_sharpe(100, 1.0) - 2.5306) < 1e-3
    assert expected_max_sharpe(1000, 1.0) > expected_max_sharpe(100, 1.0) > expected_max_sharpe(10, 1.0)


def test_deflation_lowers_confidence():
    rng = np.random.default_rng(1)
    r = rng.normal(0.0008, 0.01, 252 * 3)
    assert deflated_sharpe(r, 100) < deflated_sharpe(r, 10) < probabilistic_sharpe(r)


def test_pbo_noise_vs_real_edge():
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 1, (1000, 50))
    assert 0.3 < pbo(noise, 10)["pbo"] < 0.7
    real = noise.copy()
    real[:, 0] += 0.3
    assert pbo(real, 10)["pbo"] < 0.05


def test_drawdown_bootstrap_summary(tmp_path):
    assert max_drawdown([1, -2, -1, 3, -5]) == 5
    rng = np.random.default_rng(3)
    r = rng.normal(0.1, 1, 500)
    est, lo, hi = block_bootstrap(r, block=10, n_boot=300)
    assert lo < est < hi
    s = summary(r, n_trials=50)
    assert s["dsr"] < s["psr"] and s["days"] == 500
    log = TrialLog(tmp_path / "t.csv")
    log.add("001-x", "2026-08..11", variants=3, sharpe=1.2)
    log.add("002-y", "2026-08..11")
    assert log.n_trials() == 4 and log.n_trials("001-x") == 3
