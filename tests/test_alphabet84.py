"""alphabet-84 catalog registration + wave-2 smoke."""

from __future__ import annotations

from pathlib import Path

from pm.bars import make_synthetic_ohlcv
from pm.pipeline import describe_readiness, load_config
from pm.state.alphabet_wave2 import WAVE2_STATE_IDS, compute_alphabet_wave2
from pm.state.catalog import ALPHABET84_STATE_IDS, DEFAULT_STATE_IDS, V1_STATE_IDS
from pm.state.registry import build_state_matrix, list_state_ids


def test_alphabet84_cardinality():
    assert len(WAVE2_STATE_IDS) == 41
    assert len(ALPHABET84_STATE_IDS) == 84
    assert DEFAULT_STATE_IDS == ALPHABET84_STATE_IDS
    assert set(ALPHABET84_STATE_IDS).issubset(set(list_state_ids()))
    assert len(set(ALPHABET84_STATE_IDS)) == 84


def test_wave2_compute_smoke():
    bars = make_synthetic_ohlcv(n=500, seed=77)
    X = compute_alphabet_wave2(bars)
    assert list(X.columns) == list(WAVE2_STATE_IDS)
    assert len(X) == len(bars)
    # clv is defined on every bar
    assert X["clv"].notna().all()


def test_build_alphabet84_matrix():
    bars = make_synthetic_ohlcv(n=600, seed=78)
    X = build_state_matrix(bars, list(ALPHABET84_STATE_IDS))
    assert list(X.columns) == list(ALPHABET84_STATE_IDS)
    # v1 tail should be mostly finite after ATR warmup
    tail = X[list(V1_STATE_IDS)].iloc[300:]
    assert tail.notna().all().all()


def test_default_config_is_handoff_protocol():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "configs" / "default.yaml")
    status = describe_readiness(cfg)
    assert cfg["target"]["horizon"] == 90
    assert cfg["target"]["barrier_tau"] == 4.5
    assert cfg["purge"] == 90
    assert len(cfg["state_ids"]) == 84
    assert status["ready_for_train"] is True
