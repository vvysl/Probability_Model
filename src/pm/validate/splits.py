"""Splits for labels that span time.

Every row i has a start t0[i] (when features are known) and an end t1[i] (when its label is known).
A training row leaks into a test block if its label window [t0, t1] overlaps the block: such rows
are purged. Rows starting within `embargo` after a test block are dropped too (serial correlation).
Times are int64 (e.g. ns since epoch) or anything numpy can compare.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Fold:
    train: np.ndarray
    test: np.ndarray
    groups: tuple[int, ...] = ()


def _as_arrays(t0, t1):
    t0 = np.asarray(t0)
    t1 = t0 if t1 is None else np.asarray(t1)
    if t0.shape != t1.shape:
        raise ValueError("t0 and t1 must have the same length")
    if (t1 < t0).any():
        raise ValueError("label end t1 must not precede start t0")
    return t0, t1


def purge_train(train: np.ndarray, t0, t1, blocks, embargo=0) -> np.ndarray:
    """Training indices left after removing overlap with test blocks [(start, end), ...] and the embargo."""
    t0, t1 = _as_arrays(t0, t1)
    keep = np.ones(len(train), dtype=bool)
    a, b = t0[train], t1[train]
    for s, e in blocks:
        keep &= ~((a <= e) & (b >= s))           # label window overlaps the block
        keep &= ~((a > e) & (a <= e + embargo))  # starts inside the embargo after the block
    return train[keep]


def walk_forward(t0, t1=None, test_starts=(), test_ends=(), train_start=None, train_len=None,
                 embargo=0) -> list[Fold]:
    """Train on the past only (expanding, or rolling with train_len), test on [start, end) blocks."""
    t0, t1 = _as_arrays(t0, t1)
    idx = np.arange(len(t0))
    folds = []
    for s, e in zip(test_starts, test_ends):
        test = idx[(t0 >= s) & (t0 < e)]
        lo = train_start if train_start is not None else t0.min()
        if train_len is not None:
            lo = max(lo, s - train_len)
        train = idx[(t0 >= lo) & (t0 < s)]
        train = purge_train(train, t0, t1, [(s, e)], embargo)
        if len(test) and len(train):
            folds.append(Fold(train, test))
    return folds


def yearly_walk_forward(times_ns, t1_ns=None, first_test_year=2020, last_test_year=None, train_from_year=None,
                        embargo_ns=0) -> list[Fold]:
    """Retrain once a year: for each test year Y train on all rows before Y (from train_from_year)."""
    import pandas as pd

    t0 = np.asarray(times_ns, dtype="int64")
    years = pd.to_datetime(t0, utc=True).year
    last = int(years.max()) if last_test_year is None else last_test_year
    ts = lambda y: pd.Timestamp(f"{y}-01-01", tz="UTC").value  # noqa: E731
    starts = [ts(y) for y in range(first_test_year, last + 1)]
    ends = [ts(y + 1) for y in range(first_test_year, last + 1)]
    lo = ts(train_from_year) if train_from_year else None
    return walk_forward(t0, t1_ns, starts, ends, train_start=lo, embargo=embargo_ns)


def cpcv(t0, t1=None, n_groups=6, k_test=2, embargo=0) -> list[Fold]:
    """Combinatorial purged CV: rows cut into n_groups contiguous groups, every k_test-subset is a test set."""
    t0, t1 = _as_arrays(t0, t1)
    order = np.argsort(t0, kind="stable")
    bounds = np.array_split(order, n_groups)
    folds = []
    for comb in combinations(range(n_groups), k_test):
        test = np.sort(np.concatenate([bounds[g] for g in comb]))
        train = np.sort(np.concatenate([bounds[g] for g in range(n_groups) if g not in comb]))
        blocks = [(t0[bounds[g]].min(), t0[bounds[g]].max()) for g in comb]
        folds.append(Fold(purge_train(train, t0, t1, blocks, embargo), test, comb))
    return folds


def cpcv_paths(n_groups: int, k_test: int) -> int:
    """Number of full backtest paths CPCV yields: C(N, k) * k / N."""
    from math import comb

    return comb(n_groups, k_test) * k_test // n_groups
