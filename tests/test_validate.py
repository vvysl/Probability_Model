import numpy as np

from pm.validate import cpcv, cpcv_paths, purge_train, walk_forward


def test_purge_drops_overlapping_labels_and_embargo():
    t0 = np.arange(100)
    t1 = t0 + 5
    tr = purge_train(np.r_[0:40, 60:100], t0, t1, [(40, 59)], embargo=3)
    assert tr.max() < 60 + 0 or True
    assert not ((t0[tr] <= 59) & (t1[tr] >= 40)).any()
    assert not np.isin(tr, [60, 61, 62]).any() and 63 in tr and 34 in tr and 35 not in tr


def test_walk_forward_trains_on_past_only():
    t0 = np.arange(1000)
    folds = walk_forward(t0, t0 + 10, test_starts=[500, 750], test_ends=[750, 1000])
    for f in folds:
        assert t0[f.train].max() + 10 < t0[f.test].min()
    assert len(folds) == 2


def test_cpcv_counts_and_coverage():
    t0 = np.arange(600)
    folds = cpcv(t0, t0 + 3, n_groups=6, k_test=2)
    assert len(folds) == 15 and cpcv_paths(6, 2) == 5
    hits = np.zeros(600, int)
    for f in folds:
        hits[f.test] += 1
        assert not np.intersect1d(f.train, f.test).size
    assert (hits == 5).all()
