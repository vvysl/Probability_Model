"""Probability of backtest overfitting via combinatorially symmetric cross-validation (CSCV)."""

from __future__ import annotations

from itertools import combinations

import numpy as np


def pbo(returns: np.ndarray, n_splits: int = 16, metric=None) -> dict:
    """returns: T x N matrix, one column per tried configuration, same periods.

    The rows are cut into n_splits blocks; for every half/half split the configuration best in-sample is
    ranked out of sample. PBO = share of splits where that winner falls below the out-of-sample median.
    """
    M = np.asarray(returns, float)
    if M.ndim != 2 or M.shape[1] < 2:
        raise ValueError("need a T x N matrix with N >= 2 configurations")
    if n_splits % 2 or n_splits < 2:
        raise ValueError("n_splits must be even")
    if metric is None:
        def metric(x):
            s = x.std(axis=0, ddof=1)
            return np.where(s > 0, x.mean(axis=0) / np.where(s > 0, s, 1), -np.inf)
    blocks = np.array_split(np.arange(len(M)), n_splits)
    logits, deg = [], []
    for comb in combinations(range(n_splits), n_splits // 2):
        ins = np.concatenate([blocks[i] for i in comb])
        oos = np.concatenate([blocks[i] for i in range(n_splits) if i not in comb])
        best = int(np.argmax(metric(M[ins])))
        m_oos = metric(M[oos])
        rank = (m_oos < m_oos[best]).sum() + 0.5 * ((m_oos == m_oos[best]).sum() - 1)
        w = (rank + 1) / (M.shape[1] + 1)  # relative rank in (0, 1)
        logits.append(np.log(w / (1 - w)))
        deg.append(m_oos[best])
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "logits": logits, "oos_metric_of_winner": np.array(deg),
            "n_splits": n_splits, "n_combinations": len(logits)}
