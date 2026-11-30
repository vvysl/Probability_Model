"""Logistic side twin + Pine export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pm.bars import make_synthetic_ohlcv
from pm.export.pine_side import (
    COEFF_BEGIN,
    COEFF_END,
    PINE_FEATURE_IDS,
    export_side_pine,
    render_coeff_block,
    render_side_pine,
    write_placeholder_pine,
)
from pm.model.logistic_side import LogisticSidePredictor
from pm.pipeline import load_config
from pm.state.catalog import DEFAULT_STATE_IDS


def test_pine_feature_ids_match_default_catalog():
    assert tuple(PINE_FEATURE_IDS) == tuple(DEFAULT_STATE_IDS)
    assert len(PINE_FEATURE_IDS) == 43


def test_logistic_side_fit_predict_proba():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 8))
    y = rng.choice([-1, 0, 1], size=300, p=[0.3, 0.4, 0.3])
    model = LogisticSidePredictor(max_iter=400)
    model.fit(X, y, feature_names=[f"f{i}" for i in range(8)])
    proba = model.predict_proba(X[:12])
    assert proba.shape == (12, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    bundle = model.export_bundle()
    assert len(bundle["feature_names"]) == 8
    assert np.asarray(bundle["coef"]).shape == (3, 8)


def test_logistic_distill_from_soft():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(200, 5))
    soft = rng.random(size=(200, 3))
    soft = soft / soft.sum(axis=1, keepdims=True)
    model = LogisticSidePredictor(max_iter=300)
    model.fit_distill(X, soft, feature_names=[f"f{i}" for i in range(5)])
    assert model.predict_proba(X[:3]).shape == (3, 3)


def test_render_placeholder_pine(tmp_path: Path):
    out = write_placeholder_pine(tmp_path / "side.pine")
    text = out.read_text(encoding="utf-8")
    assert text.startswith("//@version=6")
    assert COEFF_BEGIN in text and COEFF_END in text
    assert "P(up first)" in text
    assert "P(move)" in text
    assert text.count(COEFF_BEGIN) == 1


def test_render_coeff_block_and_inject():
    n = len(PINE_FEATURE_IDS)
    bundle = {
        "feature_names": list(PINE_FEATURE_IDS),
        "mean": [0.0] * n,
        "scale": [1.0] * n,
        "coef": np.zeros((3, n)).tolist(),
        "intercept": [0.1, 0.2, 0.3],
        "class_order": ["down", "none", "up"],
    }
    block = render_coeff_block(bundle)
    assert "array.from(" in block
    assert "intercept_up   = 0.3" in block
    pine = render_side_pine(bundle)
    assert "array.from(" in pine
    assert pine.startswith("//@version=6")


def test_export_side_pine_on_synthetic(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "default.yaml")
    # larger n so ATR / session features warm up under holdout+purge
    bars = make_synthetic_ohlcv(n=4000, seed=7)
    out = tmp_path / "side_probability.pine"
    result = export_side_pine(
        root / "configs" / "default.yaml",
        out_path=out,
        mode="direct",
        bars=bars,
    )
    assert out.is_file()
    text = out.read_text(encoding="utf-8")
    assert text.startswith("//@version=6")
    assert "array.from(" in text
    assert result["n_features"] == 43
    assert result["metrics"]["n"] > 0
    meta = Path(result["meta_path"])
    assert meta.is_file()


def test_export_rejects_wrong_feature_set(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg_path = tmp_path / "bad.yaml"
    cfg_path.write_text(
        "symbol: ES\ntimeframe: '1m'\ndata_path: null\n"
        "horizons: [30]\ntarget_id: atr_barrier_first\n"
        "target: {horizon: 30, atr_period: 14, barrier_tau: 2.0}\n"
        "state_ids: [ret_atr_1, body_atr]\n"
        "holdout_frac: 0.2\npurge: 30\n"
        "model: {backend: hgb}\n",
        encoding="utf-8",
    )
    bars = make_synthetic_ohlcv(n=800, seed=3)
    with pytest.raises(ValueError, match="DEFAULT_STATE_IDS"):
        export_side_pine(cfg_path, out_path=tmp_path / "x.pine", bars=bars)
