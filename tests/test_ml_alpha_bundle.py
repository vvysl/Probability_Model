"""MlAlphaBundleV1 schema validation + JSON roundtrip."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from pm.export.ml_alpha_bundle import (
    BUNDLE_VERSION,
    PROTOCOL_ID,
    MlAlphaBundleError,
    build_bundle_from_cascade,
    build_bundle_from_policy,
    build_ml_alpha_bundle,
    default_quanqora_feature_map,
    load_ml_alpha_bundle,
    minimal_fixture_bundle,
    validate_ml_alpha_bundle,
    write_ml_alpha_bundle,
)
from pm.pipeline import load_config
from pm.policy.side_edge import SideEdgeQ90Policy
from pm.state.catalog import ALPHABET84_STATE_IDS


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "ml_alpha_bundle_v1_minimal.json"


def test_minimal_fixture_validates_and_roundtrips(tmp_path: Path):
    bundle = minimal_fixture_bundle()
    assert bundle["bundle_version"] == BUNDLE_VERSION
    assert bundle["source"]["protocol_id"] == PROTOCOL_ID
    assert bundle["label"]["n_bars"] == 90
    assert bundle["label"]["barrier_tau"] == 4.5
    assert bundle["model"]["policy"]["id"] == "side_edge_q90"
    assert bundle["model"]["calibration"]["method"] == "isotonic"
    assert bundle["deferred"]["cascade_entry"] is False
    assert bundle["ml_baselines"]["protocol_id"] == PROTOCOL_ID

    path = write_ml_alpha_bundle(tmp_path / "bundle.json", bundle)
    loaded = load_ml_alpha_bundle(path)
    assert loaded == bundle


def test_committed_fixture_file_roundtrip():
    assert FIXTURE.is_file()
    loaded = load_ml_alpha_bundle(FIXTURE)
    assert loaded["bundle_version"] == BUNDLE_VERSION
    # rewrite via validate path
    validate_ml_alpha_bundle(loaded)
    assert len(loaded["state"]["feature_ids"]) >= 1


def test_full_alphabet84_bundle():
    policy = SideEdgeQ90Policy(threshold_value=0.15, quantile=0.90)
    cfg = load_config(ROOT / "configs" / "default.yaml")
    bundle = build_bundle_from_policy(
        policy,
        cfg,
        commit="abc123",
        trained_at="2026-12-04T12:00:00Z",
        data_fingerprint="test|n=0",
    )
    assert bundle["state"]["feature_ids"] == list(ALPHABET84_STATE_IDS)
    assert bundle["state"]["alphabet_id"] == "pm_alphabet84_v1"
    assert bundle["market"]["root"] == "ES"
    assert "NQ" in bundle["market"]["aux_roots"]
    assert bundle["state"]["quanqora_feature_map"]["vwap_dist"] == "vwap_dist"
    assert bundle["state"]["quanqora_feature_map"]["ret_atr_1"] is None
    assert bundle["ml_baselines"]["n_bars"] == 90
    assert bundle["ml_baselines"]["barrier_tau"] == 4.5


def test_build_from_cascade_results():
    cfg = {
        "symbol": "ES",
        "timeframe": "1m",
        "state_ids": list(ALPHABET84_STATE_IDS[:8]),
        "horizons": [90],
        "target": {"horizon": 90, "atr_period": 14, "barrier_tau": 4.5},
        "policy": {"id": "side_edge_q90", "quantile": 0.90},
    }
    results = {
        "side": {
            "policy": {
                "policy_id": "side_edge_q90",
                "quantile": 0.90,
                "threshold_value": 0.18,
                "edge_def": "abs(p_up - 0.5)",
                "direction_rule": "sign(p_up - 0.5)",
            }
        }
    }
    bundle = build_bundle_from_cascade(
        results,
        cfg,
        artifacts_dir="artifacts/cascade",
        data_fingerprint="unit-test",
        commit="deadbeef",
    )
    assert bundle["model"]["policy"]["threshold_value"] == 0.18
    assert bundle["model"]["side_head"] == "cascade_model.joblib"
    assert bundle["model"]["calibration"]["artifact"] == "isotonic_side.joblib"
    assert len(bundle["state"]["feature_ids"]) == 8


def test_validation_rejects_bad_protocol_and_threshold():
    bundle = minimal_fixture_bundle()
    bad = copy.deepcopy(bundle)
    bad["source"]["protocol_id"] = "wrong"
    with pytest.raises(MlAlphaBundleError, match="protocol_id"):
        validate_ml_alpha_bundle(bad)

    bad2 = copy.deepcopy(bundle)
    bad2["model"]["policy"]["threshold_value"] = 0.9
    with pytest.raises(MlAlphaBundleError, match="threshold_value"):
        validate_ml_alpha_bundle(bad2)

    bad3 = copy.deepcopy(bundle)
    bad3["deferred"]["cascade_entry"] = True
    with pytest.raises(MlAlphaBundleError, match="cascade_entry"):
        validate_ml_alpha_bundle(bad3)


def test_quanqora_map_covers_ids():
    ids = ["vwap_dist", "ret_atr_1", "clv"]
    fmap = default_quanqora_feature_map(ids)
    assert fmap == {"vwap_dist": "vwap_dist", "ret_atr_1": None, "clv": None}


def test_cli_fixture_export(tmp_path: Path):
    from pm.__main__ import main

    out = tmp_path / "out.json"
    main(["export-alpha-bundle", "--fixture", "--out", str(out)])
    loaded = load_ml_alpha_bundle(out)
    assert loaded["bundle_version"] == BUNDLE_VERSION


def test_cli_from_policy(tmp_path: Path):
    from pm.__main__ import main

    pol = {
        "policy_id": "side_edge_q90",
        "quantile": 0.90,
        "threshold_value": 0.11,
        "edge_def": "abs(p_up - 0.5)",
        "direction_rule": "sign(p_up - 0.5)",
    }
    pol_path = tmp_path / "policy.json"
    pol_path.write_text(json.dumps(pol), encoding="utf-8")
    out = tmp_path / "bundle.json"
    main(
        [
            "export-alpha-bundle",
            "--config",
            str(ROOT / "configs" / "default.yaml"),
            "--from-policy",
            str(pol_path),
            "--out",
            str(out),
            "--data-fingerprint",
            "cli-test",
        ]
    )
    loaded = load_ml_alpha_bundle(out)
    assert loaded["model"]["policy"]["threshold_value"] == 0.11
    assert loaded["state"]["feature_ids"] == list(ALPHABET84_STATE_IDS)
    assert loaded["source"]["data_fingerprint"] == "cli-test"


def test_build_ml_alpha_bundle_rejects_empty_features():
    with pytest.raises(MlAlphaBundleError, match="feature_ids"):
        build_ml_alpha_bundle(threshold_value=0.1, feature_ids=[])
