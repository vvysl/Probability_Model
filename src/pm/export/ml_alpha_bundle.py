"""
MlAlphaBundleV1 — frozen ML → Quanqora bridge export.

Probability_Model writes this JSON artifact; Quanqora consumes it by file
exchange (hyp shelf / detector), not by importing this package.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from pm.policy.side_edge import POLICY_ID, SideEdgeQ90Policy
from pm.state.catalog import ALPHABET84_STATE_IDS

BUNDLE_VERSION = "ml_alpha_bundle_v1"
PROTOCOL_ID = "side_edge_q90_n90_tau4p5"
ALPHABET_ID = "pm_alphabet84_v1"
FEATURE_COMPUTE_VERSION = "0.1.0"

# Locked ML baselines (Quanqora FIT may tune from these; not blank slate).
BASELINE_N_BARS = 90
BASELINE_ATR_PERIOD = 14
BASELINE_BARRIER_TAU = 4.5
BASELINE_POLICY_QUANTILE = 0.90

# Wave-1 ids share economics with Quanqora Core A KEEP (same string when known).
# All other PM ids are PM-only lineage → null (no Quanqora package import).
_QUANQORA_SHARED_IDS: frozenset[str] = frozenset(
    {
        "vwap_dist",
        "session_range_pos",
        "dist_session_extreme_atr",
        "gap_atr",
        "mins_in_session",
        "mins_to_session_end",
        "session_vol_frac",
        "gk_rv_ratio",
        "range_compression",
        "vol_pct",
        "ret_skew",
        "ret_accel",
        "sma_open_approach",
    }
)

_REQUIRED_TOP = (
    "bundle_version",
    "source",
    "market",
    "state",
    "label",
    "model",
    "event_detector",
    "barriers_as_exits",
    "session_filters",
    "costs",
    "prop_context",
    "deferred",
    "ml_baselines",
)


class MlAlphaBundleError(ValueError):
    """Invalid or incomplete MlAlphaBundleV1 payload."""


def default_quanqora_feature_map(
    feature_ids: list[str] | tuple[str, ...],
) -> dict[str, str | None]:
    """PM feature id → Quanqora KEEP id when shared; else null."""
    out: dict[str, str | None] = {}
    for fid in feature_ids:
        out[str(fid)] = str(fid) if fid in _QUANQORA_SHARED_IDS else None
    return out


def resolve_git_commit(repo_root: Path | str | None = None) -> str:
    """Best-effort HEAD sha; ``unknown`` when git is unavailable."""
    cwd = Path(repo_root) if repo_root else Path(__file__).resolve().parents[3]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def data_fingerprint_from_bars(
    bars: Any | None,
    *,
    window_id: str | None = None,
) -> str:
    """
    Compact bars fingerprint (length + time span + content hash of OHLC).

    Never embeds raw bars. ``window_id`` overrides when an external id exists.
    """
    if window_id:
        return str(window_id)
    if bars is None:
        return "unset"
    try:
        n = int(len(bars))
        t0 = str(bars.index[0]) if n else "empty"
        t1 = str(bars.index[-1]) if n else "empty"
        # Hash a thin sample of close values — identity without dumping series.
        closes = bars["close"].to_numpy(dtype=float) if "close" in bars.columns else None
        if closes is not None and len(closes):
            step = max(1, len(closes) // 64)
            sample = closes[::step].tobytes()
            digest = hashlib.sha256(sample).hexdigest()[:16]
        else:
            digest = "noclose"
        return f"n={n}|{t0}..{t1}|sha256_16={digest}"
    except Exception:
        return "unreadable"


def ml_baselines_block(
    *,
    n_bars: int = BASELINE_N_BARS,
    barrier_tau: float = BASELINE_BARRIER_TAU,
    atr_period: int = BASELINE_ATR_PERIOD,
    policy_quantile: float = BASELINE_POLICY_QUANTILE,
) -> dict[str, Any]:
    """
    Explicit ML baseline record for Quanqora FIT.

    FIT may tune away from these numbers; they remain the declared ML start.
    """
    return {
        "n_bars": int(n_bars),
        "barrier_tau": float(barrier_tau),
        "atr_period": int(atr_period),
        "policy_id": POLICY_ID,
        "policy_quantile": float(policy_quantile),
        "calibration": "isotonic",
        "alphabet_id": ALPHABET_ID,
        "protocol_id": PROTOCOL_ID,
        "note": (
            "ML locked baselines for bridge v1. Quanqora FIT may refine "
            "n/τ/threshold from these values; do not treat as blank slate."
        ),
    }


def build_ml_alpha_bundle(
    *,
    threshold_value: float,
    feature_ids: list[str] | tuple[str, ...] | None = None,
    commit: str | None = None,
    trained_at: str | None = None,
    data_fingerprint: str = "unset",
    root: str = "ES",
    aux_roots: list[str] | None = None,
    signal_tf: str = "1m",
    session_clock: str = "Europe/Warsaw",
    n_bars: int = BASELINE_N_BARS,
    atr_period: int = BASELINE_ATR_PERIOD,
    barrier_tau: float = BASELINE_BARRIER_TAU,
    policy_quantile: float = BASELINE_POLICY_QUANTILE,
    side_head_ref: str = "cascade_model.joblib",
    calibration_fitted_on: str = "train_dev",
    calibration_artifact: str = "isotonic_side.joblib",
    alphabet_id: str = ALPHABET_ID,
    feature_compute_version: str = FEATURE_COMPUTE_VERSION,
    quanqora_feature_map: Mapping[str, str | None] | None = None,
    account_class: str = "demo_or_eval",
    prop_firm: str = "Lucid",
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """
    Construct a validated ``MlAlphaBundleV1`` dict (Plan §2.2 + ml_baselines).

    ``threshold_value`` must be the frozen train/dev q90 edge — never re-fit OOS.
    """
    ids = list(feature_ids) if feature_ids is not None else list(ALPHABET84_STATE_IDS)
    if not ids:
        raise MlAlphaBundleError("feature_ids must be non-empty")
    fmap = (
        dict(quanqora_feature_map)
        if quanqora_feature_map is not None
        else default_quanqora_feature_map(ids)
    )
    bundle: dict[str, Any] = {
        "bundle_version": BUNDLE_VERSION,
        "source": {
            "repo": "Probability_Model",
            "commit": commit if commit is not None else resolve_git_commit(repo_root),
            "protocol_id": PROTOCOL_ID,
            "trained_at": trained_at
            or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_fingerprint": str(data_fingerprint),
        },
        "market": {
            "root": str(root),
            "aux_roots": list(aux_roots) if aux_roots is not None else ["NQ"],
            "signal_tf": str(signal_tf),
            "session_clock": str(session_clock),
        },
        "state": {
            "alphabet_id": str(alphabet_id),
            "feature_ids": ids,
            "feature_compute_version": str(feature_compute_version),
            "quanqora_feature_map": fmap,
        },
        "label": {
            "target_id": "atr_barrier_first",
            "n_bars": int(n_bars),
            "atr_period": int(atr_period),
            "barrier_tau": float(barrier_tau),
            "same_bar_double_hit": "none",
        },
        "model": {
            "side_head": str(side_head_ref),
            "calibration": {
                "method": "isotonic",
                "fitted_on": str(calibration_fitted_on),
                "artifact": str(calibration_artifact),
            },
            "policy": {
                "id": POLICY_ID,
                "edge_def": "abs(p_up - 0.5)",
                "threshold_rule": "quantile",
                "quantile": float(policy_quantile),
                "threshold_value": float(threshold_value),
                "direction_rule": "sign(p_up - 0.5)",
            },
        },
        "event_detector": {
            "trigger": "policy_fire",
            "order_type": "market",
            "arm_time": "decision_close",
            "fill_px": "next_bar_open + exec_penalty",
            "gap_rule": "open",
            "same_bar": "canon",
            "one_event": "one",
            "adverse": "soft",
        },
        "barriers_as_exits": {
            "stop_rule": "entry ∓ barrier_tau * ATR(atr_period)",
            "target_rule": "entry ± barrier_tau * ATR(atr_period)",
            "time_exit_rule": "n_bars",
            "rr_geometry": "1:1_atr_tau",
        },
        "session_filters": {
            "allow_sessions": [],
            "deny_sessions": [],
        },
        "costs": {
            "cost_model_id": "retail_futures_benchmark_v1",
            "execution_model_id": "ohlcv_1m_execution_v1",
            "research_tier_schedule": (
                "RAW=gross(+net diag); FIT=base; LOCK=stress; "
                "OOS/VERDICT=freeze normal"
            ),
        },
        "prop_context": {
            "prop_firm": str(prop_firm),
            "account_class": str(account_class),
            "not_in_research_passport": True,
        },
        "deferred": {
            "cascade_entry": False,
            "cascade_position": False,
        },
        "ml_baselines": ml_baselines_block(
            n_bars=n_bars,
            barrier_tau=barrier_tau,
            atr_period=atr_period,
            policy_quantile=policy_quantile,
        ),
    }
    validate_ml_alpha_bundle(bundle)
    return bundle


def build_bundle_from_cascade(
    results: Mapping[str, Any],
    cfg: Mapping[str, Any],
    *,
    artifacts_dir: Path | str | None = None,
    bars: Any | None = None,
    data_fingerprint: str | None = None,
    commit: str | None = None,
    repo_root: Path | str | None = None,
) -> dict[str, Any]:
    """
    Wire ``MlAlphaBundleV1`` from a ``run_train_cascade`` result + config.

    Artifact refs are basename paths relative to the cascade artifacts dir.
    """
    policy = results.get("side", {}).get("policy") or {}
    thr = policy.get("threshold_value")
    if thr is None:
        raise MlAlphaBundleError(
            "cascade results missing side.policy.threshold_value; "
            "train with SideEdgeQ90Policy first"
        )
    state_ids = list(cfg.get("state_ids") or ALPHABET84_STATE_IDS)
    tcfg = cfg.get("target") or {}
    horizons = cfg.get("horizons") or [BASELINE_N_BARS]
    n_bars = int(tcfg.get("horizon") or horizons[0])
    atr_period = int(tcfg.get("atr_period", BASELINE_ATR_PERIOD))
    barrier_tau = float(tcfg.get("barrier_tau", BASELINE_BARRIER_TAU))
    pcfg = cfg.get("policy") or {}
    quantile = float(pcfg.get("quantile", BASELINE_POLICY_QUANTILE))

    art = Path(artifacts_dir) if artifacts_dir else None
    side_ref = "cascade_model.joblib"
    cal_ref = "isotonic_side.joblib"
    if art is not None:
        side_ref = (art / "cascade_model.joblib").name
        cal_ref = (art / "isotonic_side.joblib").name

    fp = data_fingerprint
    if fp is None:
        fp = data_fingerprint_from_bars(bars)

    aux = cfg.get("aux_roots")
    if aux is None:
        aux = ["NQ"]

    return build_ml_alpha_bundle(
        threshold_value=float(thr),
        feature_ids=state_ids,
        commit=commit,
        data_fingerprint=fp,
        root=str(cfg.get("symbol") or "ES"),
        aux_roots=list(aux),
        signal_tf=str(cfg.get("timeframe") or "1m"),
        n_bars=n_bars,
        atr_period=atr_period,
        barrier_tau=barrier_tau,
        policy_quantile=quantile,
        side_head_ref=side_ref,
        calibration_fitted_on="train_dev_calibrated_side",
        calibration_artifact=cal_ref,
        repo_root=repo_root,
    )


def build_bundle_from_policy(
    policy: SideEdgeQ90Policy,
    cfg: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Build a bundle from a frozen policy + optional config overlays."""
    cfg = dict(cfg or {})
    tcfg = cfg.get("target") or {}
    horizons = cfg.get("horizons") or [BASELINE_N_BARS]
    root = str(cfg.get("symbol") or kwargs.pop("root", "ES"))
    kwargs.pop("root", None)
    return build_ml_alpha_bundle(
        threshold_value=float(policy.threshold_value),
        feature_ids=list(cfg.get("state_ids") or ALPHABET84_STATE_IDS),
        root=root,
        n_bars=int(tcfg.get("horizon") or horizons[0]),
        atr_period=int(tcfg.get("atr_period", BASELINE_ATR_PERIOD)),
        barrier_tau=float(tcfg.get("barrier_tau", BASELINE_BARRIER_TAU)),
        policy_quantile=float(policy.quantile),
        **kwargs,
    )


def validate_ml_alpha_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Validate schema shape and locked protocol fields; return the same mapping as dict."""
    if not isinstance(bundle, Mapping):
        raise MlAlphaBundleError("bundle must be a mapping")
    missing = [k for k in _REQUIRED_TOP if k not in bundle]
    if missing:
        raise MlAlphaBundleError(f"missing top-level keys: {missing}")

    if bundle["bundle_version"] != BUNDLE_VERSION:
        raise MlAlphaBundleError(
            f"bundle_version must be {BUNDLE_VERSION!r}, got {bundle['bundle_version']!r}"
        )

    source = bundle["source"]
    _require_keys(source, ("repo", "commit", "protocol_id", "trained_at", "data_fingerprint"), "source")
    if source["protocol_id"] != PROTOCOL_ID:
        raise MlAlphaBundleError(
            f"source.protocol_id must be {PROTOCOL_ID!r}, got {source['protocol_id']!r}"
        )
    if source.get("repo") != "Probability_Model":
        raise MlAlphaBundleError("source.repo must be 'Probability_Model'")

    market = bundle["market"]
    _require_keys(market, ("root", "signal_tf", "session_clock"), "market")
    if not isinstance(market.get("aux_roots", []), list):
        raise MlAlphaBundleError("market.aux_roots must be a list")

    state = bundle["state"]
    _require_keys(
        state,
        ("alphabet_id", "feature_ids", "feature_compute_version"),
        "state",
    )
    fids = state["feature_ids"]
    if not isinstance(fids, list) or not fids:
        raise MlAlphaBundleError("state.feature_ids must be a non-empty list")
    if not all(isinstance(x, str) and x for x in fids):
        raise MlAlphaBundleError("state.feature_ids entries must be non-empty strings")
    if len(set(fids)) != len(fids):
        raise MlAlphaBundleError("state.feature_ids must be unique")
    fmap = state.get("quanqora_feature_map")
    if fmap is not None:
        if not isinstance(fmap, Mapping):
            raise MlAlphaBundleError("state.quanqora_feature_map must be a mapping")
        for k, v in fmap.items():
            if not isinstance(k, str):
                raise MlAlphaBundleError("quanqora_feature_map keys must be strings")
            if v is not None and not isinstance(v, str):
                raise MlAlphaBundleError(
                    "quanqora_feature_map values must be str or null"
                )

    label = bundle["label"]
    _require_keys(
        label,
        ("target_id", "n_bars", "atr_period", "barrier_tau", "same_bar_double_hit"),
        "label",
    )
    if label["target_id"] != "atr_barrier_first":
        raise MlAlphaBundleError("label.target_id must be 'atr_barrier_first'")
    if label["same_bar_double_hit"] != "none":
        raise MlAlphaBundleError("label.same_bar_double_hit must be 'none'")
    _finite_number(label["n_bars"], "label.n_bars", integer=True, positive=True)
    _finite_number(label["atr_period"], "label.atr_period", integer=True, positive=True)
    _finite_number(label["barrier_tau"], "label.barrier_tau", positive=True)

    model = bundle["model"]
    _require_keys(model, ("side_head", "calibration", "policy"), "model")
    cal = model["calibration"]
    _require_keys(cal, ("method", "fitted_on", "artifact"), "model.calibration")
    if cal["method"] != "isotonic":
        raise MlAlphaBundleError("model.calibration.method must be 'isotonic'")
    policy = model["policy"]
    _require_keys(
        policy,
        (
            "id",
            "edge_def",
            "threshold_rule",
            "quantile",
            "threshold_value",
            "direction_rule",
        ),
        "model.policy",
    )
    if policy["id"] != POLICY_ID:
        raise MlAlphaBundleError(f"model.policy.id must be {POLICY_ID!r}")
    if policy["threshold_rule"] != "quantile":
        raise MlAlphaBundleError("model.policy.threshold_rule must be 'quantile'")
    _finite_number(policy["quantile"], "model.policy.quantile")
    q = float(policy["quantile"])
    if not 0.0 < q < 1.0:
        raise MlAlphaBundleError("model.policy.quantile must be in (0, 1)")
    _finite_number(policy["threshold_value"], "model.policy.threshold_value")
    thr = float(policy["threshold_value"])
    if not 0.0 <= thr <= 0.5:
        raise MlAlphaBundleError(
            "model.policy.threshold_value must be in [0, 0.5] for |p-0.5| edge"
        )

    _require_keys(
        bundle["event_detector"],
        (
            "trigger",
            "order_type",
            "arm_time",
            "fill_px",
            "gap_rule",
            "same_bar",
            "one_event",
            "adverse",
        ),
        "event_detector",
    )
    if bundle["event_detector"]["trigger"] != "policy_fire":
        raise MlAlphaBundleError("event_detector.trigger must be 'policy_fire'")

    _require_keys(
        bundle["barriers_as_exits"],
        ("stop_rule", "target_rule", "time_exit_rule", "rr_geometry"),
        "barriers_as_exits",
    )
    sf = bundle["session_filters"]
    _require_keys(sf, ("allow_sessions", "deny_sessions"), "session_filters")
    if not isinstance(sf["allow_sessions"], list) or not isinstance(
        sf["deny_sessions"], list
    ):
        raise MlAlphaBundleError("session_filters lists must be lists")

    costs = bundle["costs"]
    _require_keys(
        costs,
        ("cost_model_id", "execution_model_id", "research_tier_schedule"),
        "costs",
    )
    prop = bundle["prop_context"]
    _require_keys(
        prop,
        ("prop_firm", "account_class", "not_in_research_passport"),
        "prop_context",
    )
    if prop["not_in_research_passport"] is not True:
        raise MlAlphaBundleError("prop_context.not_in_research_passport must be true")

    deferred = bundle["deferred"]
    _require_keys(deferred, ("cascade_entry", "cascade_position"), "deferred")
    if deferred["cascade_entry"] is not False or deferred["cascade_position"] is not False:
        raise MlAlphaBundleError(
            "deferred.cascade_entry/position must be false for bridge v1"
        )

    baselines = bundle["ml_baselines"]
    _require_keys(
        baselines,
        (
            "n_bars",
            "barrier_tau",
            "atr_period",
            "policy_id",
            "policy_quantile",
            "calibration",
            "alphabet_id",
            "protocol_id",
        ),
        "ml_baselines",
    )
    if baselines["protocol_id"] != PROTOCOL_ID:
        raise MlAlphaBundleError("ml_baselines.protocol_id mismatch")
    if baselines["policy_id"] != POLICY_ID:
        raise MlAlphaBundleError("ml_baselines.policy_id mismatch")

    return dict(bundle)


def bundle_to_json(bundle: Mapping[str, Any], *, indent: int = 2) -> str:
    """Serialize a validated bundle to JSON text."""
    validated = validate_ml_alpha_bundle(bundle)
    return json.dumps(validated, indent=indent, sort_keys=False) + "\n"


def write_ml_alpha_bundle(
    path: Path | str,
    bundle: Mapping[str, Any],
) -> Path:
    """Validate and write ``MlAlphaBundleV1`` JSON (no model weights / no bars)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(bundle_to_json(bundle), encoding="utf-8")
    return path


def load_ml_alpha_bundle(path: Path | str) -> dict[str, Any]:
    """Load and validate a bundle JSON file."""
    path = Path(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    return validate_ml_alpha_bundle(raw)


def minimal_fixture_bundle(
    *,
    threshold_value: float = 0.12,
    commit: str = "fixture0000000000000000000000000000000000",
    trained_at: str = "2026-12-04T00:00:00Z",
    data_fingerprint: str = "fixture|synthetic|n=0",
) -> dict[str, Any]:
    """Small valid bundle for tests / sample exchange (no trained weights)."""
    # Keep feature list short in fixtures while remaining schema-valid.
    sample_ids = list(ALPHABET84_STATE_IDS[:5])
    return build_ml_alpha_bundle(
        threshold_value=threshold_value,
        feature_ids=sample_ids,
        commit=commit,
        trained_at=trained_at,
        data_fingerprint=data_fingerprint,
        side_head_ref="fixture://side_head",
        calibration_artifact="fixture://isotonic",
        calibration_fitted_on="fixture_train_dev",
    )


def _require_keys(obj: Any, keys: tuple[str, ...], where: str) -> None:
    if not isinstance(obj, Mapping):
        raise MlAlphaBundleError(f"{where} must be a mapping")
    missing = [k for k in keys if k not in obj]
    if missing:
        raise MlAlphaBundleError(f"{where} missing keys: {missing}")


def _finite_number(
    value: Any,
    where: str,
    *,
    integer: bool = False,
    positive: bool = False,
) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise MlAlphaBundleError(f"{where} must be a number")
    if integer and isinstance(value, float) and not float(value).is_integer():
        raise MlAlphaBundleError(f"{where} must be an integer")
    if integer and isinstance(value, float):
        # allow 90.0
        pass
    x = float(value)
    if x != x or x in (float("inf"), float("-inf")):
        raise MlAlphaBundleError(f"{where} must be finite")
    if positive and x <= 0:
        raise MlAlphaBundleError(f"{where} must be > 0")
