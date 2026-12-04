"""Cascade train: Plan A side + entry/position research heads."""

from __future__ import annotations

from pathlib import Path

import pytest

from pm.bars import make_synthetic_ohlcv
from pm.live.crosstrade import CrossTradeClient
from pm.live.runtime import LiveSideEdgeRuntime, LiveStatus
from pm.pipeline import load_config
from pm.policy.side_edge import SideEdgeQ90Policy
from pm.state.catalog import V1_STATE_IDS
from pm.targets.entry_quality import EntryQualityTarget
from pm.targets.position_action import PositionActionTarget
from pm.targets.registry import list_target_ids
from pm.train_cascade import plan_a_side_labels, run_train_cascade


def test_cascade_targets_registered():
    ids = list_target_ids()
    assert "entry_quality" in ids
    assert "position_action" in ids


def test_entry_position_labels():
    bars = make_synthetic_ohlcv(n=400, seed=51)
    eq = EntryQualityTarget(horizon=90, barrier_tau=4.5).compute(bars)
    pa = PositionActionTarget(horizon=90, barrier_tau=4.5).compute(bars)
    assert eq.columns[0].startswith("entry_quality")
    assert pa.columns[0].startswith("position_action")
    assert set(eq.iloc[:, 0].dropna().unique()).issubset({0.0, 1.0})


def test_plan_a_side_labels():
    import pandas as pd

    s = pd.Series([-1.0, 0.0, 1.0, 1.0, -1.0])
    out = plan_a_side_labels(s)
    assert out.tolist()[0] == 0.0
    assert out.tolist()[1] != out.tolist()[1]  # NaN
    assert out.tolist()[2] == 1.0


def test_run_train_cascade_synthetic(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "default.yaml")
    cfg["state_ids"] = list(V1_STATE_IDS)
    cfg["data_path"] = None
    cfg["model"] = {**(cfg.get("model") or {}), "max_iter": 40, "min_samples_leaf": 10}
    bars = make_synthetic_ohlcv(n=2500, seed=52)
    result = run_train_cascade(cfg, bars=bars, artifacts_dir=tmp_path / "cascade")
    assert result["target_id"] == "cascade"
    assert result["horizon"] == 90
    assert result["barrier_tau"] == 4.5
    assert result["side"]["policy"]["policy_id"] == "side_edge_q90"
    assert result["entry"]["live_policy"] is False
    assert result["position"]["live_policy"] is False
    assert (tmp_path / "cascade" / "cascade_model.joblib").exists()
    assert (tmp_path / "cascade" / "policy_side_edge_q90.json").exists()
    cascade = result["cascade"]
    assert cascade.calibrator is not None
    assert cascade.policy is not None


def test_live_scaffold_refuses_post():
    rt = LiveSideEdgeRuntime(policy=SideEdgeQ90Policy(threshold_value=0.2))
    assert rt.status == LiveStatus.PAUSED_NO_BAR_FEED
    out = rt.on_bar_close(0.9)
    assert out["paused"] is True
    assert out["order"] is None
    with pytest.raises(RuntimeError, match="paused"):
        rt.place_from_decision(out["decision"])
    xt = CrossTradeClient()
    with pytest.raises(RuntimeError, match="paused"):
        xt.place({"symbol": "ES"})
