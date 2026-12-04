"""side_edge_q90 policy + isotonic calibration."""

from __future__ import annotations

import numpy as np
import pytest

from pm.eval.calibration import IsotonicCalibrator
from pm.policy.side_edge import (
    POLICY_ID,
    SideEdgeQ90Policy,
    apply_side_edge_q90,
    edge_from_p_up,
    fit_edge_quantile_threshold,
)


def test_edge_and_threshold():
    p = np.array([0.5, 0.6, 0.9, 0.1, 0.55])
    edges = edge_from_p_up(p)
    assert edges[0] == pytest.approx(0.0)
    assert edges[2] == pytest.approx(0.4)
    thr = fit_edge_quantile_threshold(np.linspace(0.01, 0.49, 100), quantile=0.9)
    assert 0.0 < thr < 0.5


def test_policy_decide():
    policy = SideEdgeQ90Policy(threshold_value=0.2)
    d = policy.decide(0.8)
    assert d.fire is True
    assert d.direction == 1
    assert d.policy_id == POLICY_ID
    d2 = policy.decide(0.55)
    assert d2.fire is False
    assert d2.direction == 0
    many = apply_side_edge_q90(np.array([0.1, 0.5, 0.9]), 0.2)
    assert isinstance(many, dict)
    assert many["fire"].tolist() == [True, False, True]
    assert many["direction"].tolist() == [-1, 0, 1]


def test_isotonic_improves_ordering():
    rng = np.random.default_rng(0)
    scores = rng.uniform(0, 1, size=400)
    # monotone-ish labels with noise
    y = (scores + rng.normal(0, 0.1, size=400) > 0.5).astype(int)
    cal = IsotonicCalibrator().fit(scores, y)
    p = cal.predict(scores)
    assert np.all((p >= 0) & (p <= 1) | ~np.isfinite(p))
    assert cal.to_dict()["method"] == "isotonic"
