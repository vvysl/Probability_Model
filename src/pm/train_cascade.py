"""
Cascade training: Plan A binary side + entry + position research heads.

Live policy remains side_edge_q90 on isotonic-calibrated side probs.
Entry/position heads are trained jointly for later research — not live.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from pm.bars import load_ohlcv, normalize_ohlcv
from pm.eval.binary_metrics import binary_metrics
from pm.eval.calibration import IsotonicCalibrator
from pm.eval.metrics import ternary_metrics
from pm.eval.splits import time_holdout_indices
from pm.export.ml_alpha_bundle import (
    build_bundle_from_cascade,
    write_ml_alpha_bundle,
)
from pm.model.binary import HgbBinaryPredictor
from pm.model.cascade import CascadeModel
from pm.model.hgb import DEFAULT_HGB_PARAMS, HgbTernaryPredictor
from pm.pipeline import describe_readiness, load_config
from pm.policy.side_edge import SideEdgeQ90Policy
from pm.state.registry import build_state_matrix
from pm.targets.atr_barrier import (
    LABEL_DOWN_FIRST,
    LABEL_UP_FIRST,
    AtrBarrierFirstTarget,
)
from pm.targets.entry_quality import EntryQualityTarget
from pm.targets.position_action import PositionActionTarget


def _aligned_mask(X: pd.DataFrame, y_col: pd.Series) -> np.ndarray:
    return X.notna().all(axis=1).to_numpy() & y_col.notna().to_numpy()


def _model_params(cfg: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    raw = {**(cfg.get("model") or {})}
    backend = str(raw.pop("backend", "hgb"))
    if backend == "lgbm":
        from pm.model.lgbm import DEFAULT_LGBM_PARAMS, require_lightgbm

        require_lightgbm()
        params = {**DEFAULT_LGBM_PARAMS, **raw}
        # drop HGB-only keys if present
        for k in ("class_weight", "l2_regularization", "max_iter", "min_samples_leaf", "early_stopping"):
            params.pop(k, None)
        return backend, params
    if backend != "hgb":
        raise ValueError(f"unsupported cascade backend={backend!r}")
    params = {**DEFAULT_HGB_PARAMS, **raw}
    params.setdefault("class_weight", "balanced")
    return backend, params


def _barrier_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    tcfg = cfg.get("target") or {}
    horizons = cfg.get("horizons") or [90]
    return {
        "horizon": int(tcfg.get("horizon") or horizons[0]),
        "atr_period": int(tcfg.get("atr_period", 14)),
        "barrier_tau": float(tcfg.get("barrier_tau", 4.5)),
    }


def _make_binary(backend: str, params: dict[str, Any]):
    if backend == "lgbm":
        from pm.model.lgbm import LgbmBinaryPredictor

        return LgbmBinaryPredictor(**params)
    return HgbBinaryPredictor(**params)


def _make_ternary(backend: str, params: dict[str, Any]):
    if backend == "lgbm":
        from pm.model.lgbm import LgbmTernaryPredictor

        return LgbmTernaryPredictor(**params)
    return HgbTernaryPredictor(**params)


def _train_binary(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    holdout_frac: float,
    purge: int,
    backend: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    mask = _aligned_mask(X, y)
    idx = np.flatnonzero(mask)
    if len(idx) < 50:
        raise ValueError(f"too few aligned rows: {len(idx)}")
    Xv = X.to_numpy(dtype=float)[idx]
    yv = y.to_numpy(dtype=float)[idx].astype(int)
    train_rel, hold_rel, cut_rel = time_holdout_indices(
        len(idx), holdout_frac=holdout_frac, purge=purge
    )
    model = _make_binary(backend, params)
    model.fit(Xv[train_rel], yv[train_rel])
    p_hold = model.predict_proba(Xv[hold_rel])
    p_train = model.predict_proba(Xv[train_rel])
    metrics = binary_metrics(yv[hold_rel], p_hold)
    return {
        "model": model,
        "metrics": metrics,
        "p_train": p_train,
        "y_train": yv[train_rel],
        "p_hold": p_hold,
        "y_hold": yv[hold_rel],
        "n_aligned": int(len(idx)),
        "n_train": int(len(train_rel)),
        "n_holdout": int(len(hold_rel)),
        "purge": int(purge),
        "holdout_cut_aligned": int(cut_rel),
    }


def _train_ternary(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    holdout_frac: float,
    purge: int,
    backend: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    mask = _aligned_mask(X, y)
    idx = np.flatnonzero(mask)
    if len(idx) < 50:
        raise ValueError(f"too few aligned rows: {len(idx)}")
    Xv = X.to_numpy(dtype=float)[idx]
    yv = y.to_numpy(dtype=float)[idx].astype(int)
    train_rel, hold_rel, cut_rel = time_holdout_indices(
        len(idx), holdout_frac=holdout_frac, purge=purge
    )
    model = _make_ternary(backend, params)
    model.fit(Xv[train_rel], yv[train_rel])
    proba = model.predict_proba(Xv[hold_rel])
    metrics = ternary_metrics(yv[hold_rel], proba)
    return {
        "model": model,
        "metrics": metrics,
        "n_aligned": int(len(idx)),
        "n_train": int(len(train_rel)),
        "n_holdout": int(len(hold_rel)),
        "purge": int(purge),
        "holdout_cut_aligned": int(cut_rel),
    }


def plan_a_side_labels(first: pd.Series) -> pd.Series:
    """
    Plan A binary side: keep decisive first-barrier rows only.

    up_first → 1, down_first → 0, none/ambiguous → NaN (dropped).
    """
    y = first.to_numpy(dtype=float)
    out = np.full(len(y), np.nan)
    out[y == float(LABEL_UP_FIRST)] = 1.0
    out[y == float(LABEL_DOWN_FIRST)] = 0.0
    return pd.Series(out, index=first.index, name="side_up")


def run_train_cascade(
    cfg: dict[str, Any],
    bars: pd.DataFrame | None = None,
    artifacts_dir: Path | str | None = None,
) -> dict[str, Any]:
    status = describe_readiness(cfg)
    if not status["ready_for_train"]:
        raise RuntimeError(f"config not ready: {status}")

    if bars is None:
        path = cfg.get("data_path")
        if not path:
            raise ValueError("bars not provided and config.data_path is empty")
        bars = load_ohlcv(path)
    else:
        bars = normalize_ohlcv(bars)

    bkw = _barrier_kwargs(cfg)
    backend, params = _model_params(cfg)
    holdout_frac = float(cfg.get("holdout_frac", 0.2))
    purge = int(cfg.get("purge", bkw["horizon"]))
    state_ids = list(cfg.get("state_ids") or [])
    X = build_state_matrix(bars, state_ids)

    first_tgt = AtrBarrierFirstTarget(**bkw, target_id="atr_barrier_first")
    entry_tgt = EntryQualityTarget(**bkw, target_id="entry_quality")
    pos_tgt = PositionActionTarget(**bkw, target_id="position_action")

    y_first = first_tgt.compute(bars)[first_tgt.column_name()]
    y_side = plan_a_side_labels(y_first)
    y_entry = entry_tgt.compute(bars)[entry_tgt.column_name()]
    y_pos = pos_tgt.compute(bars)[pos_tgt.column_name()]

    side_pack = _train_binary(
        X,
        y_side,
        holdout_frac=holdout_frac,
        purge=purge,
        backend=backend,
        params=params,
    )
    entry_pack = _train_binary(
        X,
        y_entry,
        holdout_frac=holdout_frac,
        purge=purge,
        backend=backend,
        params=params,
    )
    pos_pack = _train_ternary(
        X,
        y_pos,
        holdout_frac=holdout_frac,
        purge=purge,
        backend=backend,
        params=params,
    )

    # Isotonic on train-slice raw side probs; freeze policy q90 on calibrated train.
    cal = IsotonicCalibrator().fit(side_pack["p_train"], side_pack["y_train"])
    p_train_cal = cal.predict(side_pack["p_train"])
    p_hold_cal = cal.predict(side_pack["p_hold"])
    policy = SideEdgeQ90Policy.from_probs(p_train_cal, quantile=0.90)
    side_hold_metrics = binary_metrics(side_pack["y_hold"], p_hold_cal)
    policy_hold = policy.decide_many(p_hold_cal)
    n_fire = int(policy_hold["fire"].sum())
    if n_fire > 0:
        fired_y = side_pack["y_hold"][policy_hold["fire"]]
        fired_dir = policy_hold["direction"][policy_hold["fire"]]
        # direction +1 ↔ y=1, −1 ↔ y=0
        pred_up = fired_dir == 1
        hit = float(np.mean(pred_up == (fired_y == 1)))
    else:
        hit = None

    cascade = CascadeModel(
        side_model=side_pack["model"],
        entry_model=entry_pack["model"],
        position_model=pos_pack["model"],
        calibrator=cal,
        policy=policy,
        meta={
            "backend": backend,
            "horizon": bkw["horizon"],
            "barrier_tau": bkw["barrier_tau"],
            "atr_period": bkw["atr_period"],
            "protocol_id": "side_edge_q90_n90_tau4p5",
            "state_n": len(state_ids),
            "live_policy": "side_edge_q90",
            "entry_position_live": False,
        },
    )

    results: dict[str, Any] = {
        "status": status,
        "backend": backend,
        "target_id": "cascade",
        "symbol": cfg.get("symbol"),
        "horizon": bkw["horizon"],
        "barrier_tau": bkw["barrier_tau"],
        "atr_period": bkw["atr_period"],
        "purge": purge,
        "holdout_frac": holdout_frac,
        "n_state": len(state_ids),
        "side": {
            "metrics_raw": side_pack["metrics"],
            "metrics_calibrated": side_hold_metrics,
            "n_train": side_pack["n_train"],
            "n_holdout": side_pack["n_holdout"],
            "policy": policy.to_dict(),
            "policy_holdout_n_fire": n_fire,
            "policy_holdout_hit_rate": hit,
        },
        "entry": {
            "metrics": entry_pack["metrics"],
            "n_train": entry_pack["n_train"],
            "n_holdout": entry_pack["n_holdout"],
            "live_policy": False,
        },
        "position": {
            "metrics": pos_pack["metrics"],
            "n_train": pos_pack["n_train"],
            "n_holdout": pos_pack["n_holdout"],
            "live_policy": False,
        },
        "cascade_meta": cascade.to_meta(),
    }

    art = Path(artifacts_dir) if artifacts_dir else None
    if art:
        art.mkdir(parents=True, exist_ok=True)
        joblib.dump(cascade, art / "cascade_model.joblib")
        joblib.dump(cal, art / "isotonic_side.joblib")
        (art / "policy_side_edge_q90.json").write_text(
            json.dumps(policy.to_dict(), indent=2), encoding="utf-8"
        )
        # Bundle JSON only — no weights/bars dumped into the bridge artifact.
        bundle = build_bundle_from_cascade(
            results, cfg, artifacts_dir=art, bars=bars
        )
        bundle_path = write_ml_alpha_bundle(art / "ml_alpha_bundle_v1.json", bundle)
        results["ml_alpha_bundle_path"] = str(bundle_path)
        results["ml_alpha_bundle"] = bundle
        # metrics JSON after bundle so cascade object is still excluded below
        metrics_payload = {
            k: v
            for k, v in results.items()
            if k not in ("cascade", "ml_alpha_bundle")
        }
        (art / "metrics_cascade.json").write_text(
            json.dumps(metrics_payload, indent=2), encoding="utf-8"
        )
    else:
        results["ml_alpha_bundle"] = build_bundle_from_cascade(
            results, cfg, bars=bars
        )

    results["cascade"] = cascade
    return results


def train_cascade_from_config(
    config_path: Path | str,
    artifacts_dir: Path | str | None = None,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    if artifacts_dir is None:
        artifacts_dir = cfg.get("artifacts_dir") or "artifacts/cascade"
    return run_train_cascade(cfg, artifacts_dir=artifacts_dir)
