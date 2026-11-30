"""
Export the logistic side head into a TradingView Pine v6 indicator.

Pine cannot run HGB/LightGBM. We bake a multinomial logistic twin:
  z-score(x) → logits → softmax → P(down), P(none), P(up)
  P_move = 1 − P(none)
  edge   = P(up) − P(down)

Thresholds (inputs) gate long/short marks — consumption layer, not training.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pm.bars import load_ohlcv, normalize_ohlcv
from pm.eval.metrics import ternary_metrics
from pm.eval.splits import time_holdout_indices
from pm.model.hgb import HgbTernaryPredictor
from pm.model.logistic_side import LogisticSidePredictor
from pm.pipeline import describe_readiness, load_config
from pm.state.catalog import DEFAULT_STATE_IDS
from pm.state.registry import build_state_matrix
from pm.train import _aligned_mask, _hgb_params, _resolve_barrier_first


# Marker block replaced on every export (keep hand-edited Pine body stable).
COEFF_BEGIN = "// === BEGIN AUTO COEFFS (do not edit by hand) ==="
COEFF_END = "// === END AUTO COEFFS ==="

# Feature ids the Pine body computes — must match DEFAULT_STATE_IDS order.
PINE_FEATURE_IDS: tuple[str, ...] = tuple(DEFAULT_STATE_IDS)


def _fmt_float(x: float) -> str:
    v = float(x)
    if not np.isfinite(v):
        return "0.0"
    # Compact but stable
    s = f"{v:.8g}"
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s


def _array_literal(vals: list[float], *, indent: str = "    ") -> str:
    inner = ", ".join(_fmt_float(v) for v in vals)
    return f"array.from({inner})"


def render_coeff_block(bundle: dict[str, Any]) -> str:
    names = bundle["feature_names"]
    if list(names) != list(PINE_FEATURE_IDS):
        raise ValueError(
            "bundle feature_names must match PINE_FEATURE_IDS exactly; "
            f"got {names}"
        )
    mean = bundle["mean"]
    scale = bundle["scale"]
    coef = bundle["coef"]  # 3 × n
    intercept = bundle["intercept"]
    n = len(names)
    lines = [
        COEFF_BEGIN,
        f"// n_features = {n}",
        f"// class_order = {bundle.get('class_order')}",
        f"FEAT_N = {n}",
        f"feat_mean = {_array_literal(mean)}",
        f"feat_scale = {_array_literal(scale)}",
        f"coef_down = {_array_literal(coef[0])}",
        f"coef_none = {_array_literal(coef[1])}",
        f"coef_up   = {_array_literal(coef[2])}",
        f"intercept_down = {_fmt_float(intercept[0])}",
        f"intercept_none = {_fmt_float(intercept[1])}",
        f"intercept_up   = {_fmt_float(intercept[2])}",
        COEFF_END,
    ]
    return "\n".join(lines)


def pine_body_template() -> str:
    """Hand-maintained Pine v6 body; coeff block is injected between markers."""
    return r'''//@version=6
// Probability_Model — side probability (logistic twin of ATR-barrier first head)
// Chart: 1m (native research bars). Session clock: Europe/Warsaw (Quanqora canon).
// Features: DEFAULT_STATE_IDS (v1 A–E + alphabet wave-1 / Quanqora Core A subset).
// Model: multinomial logistic on z-scored state → P(down first), P(none), P(up first).
// Thresholds below are a thin consumption layer — not baked into training.
indicator(
     title = "PM Side Probability",
     shorttitle = "PM side",
     overlay = false,
     max_bars_back = 5000)

// ═══ THRESHOLDS / UI ══════════════════════════════════════════════════════
GRP_TH = "Thresholds"
i_edge_long  = input.float(0.10, "Long if edge ≥", minval = 0.0, maxval = 1.0, step = 0.01, group = GRP_TH,
     tooltip = "edge = P(up) − P(down)")
i_edge_short = input.float(0.10, "Short if −edge ≥", minval = 0.0, maxval = 1.0, step = 0.01, group = GRP_TH)
i_p_move_min = input.float(0.40, "Min P(move) = 1−P(none)", minval = 0.0, maxval = 1.0, step = 0.01, group = GRP_TH)
i_p_side_min = input.float(0.35, "Min P(favored side)", minval = 0.0, maxval = 1.0, step = 0.01, group = GRP_TH)

GRP_UI = "UI"
i_show_move  = input.bool(true, "Plot P(move)", group = GRP_UI)
i_show_edge  = input.bool(true, "Plot edge", group = GRP_UI)
i_show_marks = input.bool(true, "Mark long/short bars", group = GRP_UI)
i_block_off  = input.bool(false, "Block off_session", group = GRP_UI)

// ═══ COEFFS (replaced by `python -m pm export-pine`) ═══════════════════════
''' + "\n" + COEFF_BEGIN + """
// Neutral placeholder — run export-pine with real data to bake fitted coeffs.
FEAT_N = 43
feat_mean = array.new_float(43, 0.0)
feat_scale = array.new_float(43, 1.0)
coef_down = array.new_float(43, 0.0)
coef_none = array.new_float(43, 0.0)
coef_up   = array.new_float(43, 0.0)
intercept_down = 0.0
intercept_none = 0.0
intercept_up   = 0.0
""" + COEFF_END + r'''

// ═══ HELPERS ══════════════════════════════════════════════════════════════
safe_div(a, b) =>
    na(b) or b == 0.0 or na(a) ? na : a / b

ret_lag(src, lag) =>
    src / src[lag] - 1.0

// ═══ SESSION CLOCK (Europe/Warsaw — Quanqora canon) ═══════════════════════
TZ = "Europe/Warsaw"
mins_local = hour(time, TZ) * 60 + minute(time, TZ)
sid =
     mins_local >= 22 * 60 + 30 ? "off" :
     mins_local < 9 * 60 ? "asia" :
     mins_local < 15 * 60 + 30 ? "london" :
     mins_local < 18 * 60 ? "overlap" :
     "us"
sid_prev = sid[1]
sess_new = bar_index == 0 or sid != sid_prev
mins_to_end =
     mins_local >= 22 * 60 + 30 ? 1440.0 - mins_local :
     mins_local < 9 * 60 ? 9 * 60.0 - mins_local :
     mins_local < 15 * 60 + 30 ? 15 * 60.0 + 30.0 - mins_local :
     mins_local < 18 * 60 ? 18 * 60.0 - mins_local :
     22 * 60.0 + 30.0 - mins_local
in_off = sid == "off"
sess_ok = not i_block_off or not in_off

// Session accumulators (reset on Warsaw session change)
var float sess_open_ns = na
var float sess_cum_v = 0.0
var float sess_cum_pv = 0.0
var float sess_hi = na
var float sess_lo = na
var float gap_atr_sess = na
var float last_asia_vol = na
var float last_london_vol = na
var float last_overlap_vol = na
var float last_us_vol = na
var float last_off_vol = na
var float prev_sess_vol = na

float atr14 = ta.atr(14)
float atr60 = ta.atr(60)
float atr240 = ta.atr(240)

if sess_new
    // stash completed session volume for vol_frac median proxy (last completed)
    if bar_index > 0
        prev_sess_vol := sess_cum_v
        if sid_prev == "asia"
            last_asia_vol := sess_cum_v
        else if sid_prev == "london"
            last_london_vol := sess_cum_v
        else if sid_prev == "overlap"
            last_overlap_vol := sess_cum_v
        else if sid_prev == "us"
            last_us_vol := sess_cum_v
        else
            last_off_vol := sess_cum_v
    sess_cum_v := 0.0
    sess_cum_pv := 0.0
    sess_hi := high
    sess_lo := low
    gap_atr_sess := safe_div(open - close[1], atr14)
else
    sess_hi := math.max(nz(sess_hi, high), high)
    sess_lo := math.min(nz(sess_lo, low), low)

sess_cum_v += math.max(volume, 0.0)
tp = (high + low + close) / 3.0
sess_cum_pv += tp * math.max(volume, 0.0)
mins_in_sess = ta.barssince(sess_new)  // 1m bars ≈ minutes on native 1m chart

e_vol =
     sid == "asia" ? nz(last_asia_vol, na) :
     sid == "london" ? nz(last_london_vol, na) :
     sid == "overlap" ? nz(last_overlap_vol, na) :
     sid == "us" ? nz(last_us_vol, na) :
     nz(last_off_vol, na)
session_vol_frac = safe_div(sess_cum_v, e_vol)
vwap = safe_div(sess_cum_pv, sess_cum_v)
vwap_dist = safe_div(close - vwap, atr14)
span = sess_hi - sess_lo
session_range_pos = span > 0 ? (close - sess_lo) / span : 0.5
dist_session_extreme_atr = safe_div(math.min(close - sess_lo, sess_hi - close), atr14)
gap_atr = gap_atr_sess

// ═══ STATE FEATURES (order = DEFAULT_STATE_IDS) ═══════════════════════════
// A — returns / ATR14
f_ret_atr_1  = safe_div(ret_lag(close, 1), atr14)
f_ret_atr_3  = safe_div(ret_lag(close, 3), atr14)
f_ret_atr_5  = safe_div(ret_lag(close, 5), atr14)
f_ret_atr_15 = safe_div(ret_lag(close, 15), atr14)
f_ret_atr_30 = safe_div(ret_lag(close, 30), atr14)
f_ret_atr_60 = safe_div(ret_lag(close, 60), atr14)
// B — vol
f_atr_14 = atr14
f_atr_60 = atr60
f_atr_240 = atr240
f_atr_ratio_14_60 = safe_div(atr14, atr60)
f_atr_ratio_60_240 = safe_div(atr60, atr240)
r1 = ret_lag(close, 1)
f_rv_14 = ta.stdev(r1, 14)
f_rv_60 = ta.stdev(r1, 60)
// C — candle
body = close - open
rng = high - low
f_body_atr = safe_div(body, atr14)
f_upper_wick_atr = safe_div(high - math.max(open, close), atr14)
f_lower_wick_atr = safe_div(math.min(open, close) - low, atr14)
f_range_atr = safe_div(rng, atr14)
f_close_pos = rng > 0 ? (close - low) / rng : 0.5
f_dir_consist_15 = ta.sma(close > open ? 1.0 : 0.0, 15)
// D — trend
ema10 = ta.ema(close, 10)
ema30 = ta.ema(close, 30)
ema60 = ta.ema(close, 60)
f_dist_ema_10 = safe_div(close - ema10, atr14)
f_dist_ema_30 = safe_div(close - ema30, atr14)
f_dist_ema_60 = safe_div(close - ema60, atr14)
f_ema_slope_10 = safe_div(ema10 - ema10[5], atr14)
f_ema_slope_60 = safe_div(ema60 - ema60[15], atr14)
net30 = math.abs(close - close[30])
path30 = math.sum(math.abs(close - close[1]), 30)
f_eff_30 = safe_div(net30, path30)
// E — volume relative
f_rvol_5 = safe_div(volume, ta.sma(volume, 5))
f_rvol_30 = safe_div(volume, ta.sma(volume, 30))
vol_mean60 = ta.sma(volume, 60)
vol_std60 = ta.stdev(volume, 60)
f_vol_z_60 = safe_div(volume - vol_mean60, vol_std60)
f_vol_chg = volume / volume[1] - 1.0
f_vol_x_ret = safe_div(volume, vol_mean60) * r1
// F — alphabet wave-1
f_vwap_dist = vwap_dist
f_session_range_pos = session_range_pos
f_dist_session_extreme_atr = dist_session_extreme_atr
f_gap_atr = gap_atr
f_mins_in_session = mins_in_sess
f_mins_to_session_end = mins_to_end
f_session_vol_frac = session_vol_frac
// GK / ATR
log_hl = math.log(math.max(high / math.max(low, 1e-18), 1e-18))
log_co = math.log(math.max(close / math.max(open, 1e-18), 1e-18))
gk_bar = 0.5 * log_hl * log_hl - (2.0 * math.log(2.0) - 1.0) * log_co * log_co
gk_sig = math.sqrt(math.max(ta.sma(gk_bar, 48), 0.0))
f_gk_rv_ratio = safe_div(gk_sig * close, atr14)
f_range_compression = safe_div(ta.median(rng, 12), ta.median(rng, 48))
f_vol_pct = ta.percentrank(atr14, 1440) / 100.0
// Pine has no rolling skew — 3rd-moment / std^3 proxy (same window as Python W_SKEW=48)
log_ret = math.log(math.max(close, 1e-18)) - math.log(math.max(close[1], 1e-18))
ret_mu48 = ta.sma(log_ret, 48)
ret_sd48 = ta.stdev(log_ret, 48)
f_ret_skew = ret_sd48 == 0.0 or na(ret_sd48) ? na : ta.sma(math.pow(log_ret - ret_mu48, 3), 48) / math.pow(ret_sd48, 3)
sra = safe_div(close - close[6], atr14)
f_ret_accel = sra - sra[6]
sma20 = ta.sma(close, 20)
open_off = open - sma20
sign_open_off = open_off > 0 ? 1.0 : open_off < 0 ? -1.0 : 0.0
f_sma_open_approach = math.abs(open_off) <= 1e-18 ? 0.0 : safe_div(-sign_open_off * body, atr14)

// Pack features in DEFAULT_STATE_IDS order
feat = array.new_float(0)
array.push(feat, f_ret_atr_1)
array.push(feat, f_ret_atr_3)
array.push(feat, f_ret_atr_5)
array.push(feat, f_ret_atr_15)
array.push(feat, f_ret_atr_30)
array.push(feat, f_ret_atr_60)
array.push(feat, f_atr_14)
array.push(feat, f_atr_60)
array.push(feat, f_atr_240)
array.push(feat, f_atr_ratio_14_60)
array.push(feat, f_atr_ratio_60_240)
array.push(feat, f_rv_14)
array.push(feat, f_rv_60)
array.push(feat, f_body_atr)
array.push(feat, f_upper_wick_atr)
array.push(feat, f_lower_wick_atr)
array.push(feat, f_range_atr)
array.push(feat, f_close_pos)
array.push(feat, f_dir_consist_15)
array.push(feat, f_dist_ema_10)
array.push(feat, f_dist_ema_30)
array.push(feat, f_dist_ema_60)
array.push(feat, f_ema_slope_10)
array.push(feat, f_ema_slope_60)
array.push(feat, f_eff_30)
array.push(feat, f_rvol_5)
array.push(feat, f_rvol_30)
array.push(feat, f_vol_z_60)
array.push(feat, f_vol_chg)
array.push(feat, f_vol_x_ret)
array.push(feat, f_vwap_dist)
array.push(feat, f_session_range_pos)
array.push(feat, f_dist_session_extreme_atr)
array.push(feat, f_gap_atr)
array.push(feat, f_mins_in_session)
array.push(feat, f_mins_to_session_end)
array.push(feat, f_session_vol_frac)
array.push(feat, f_gk_rv_ratio)
array.push(feat, f_range_compression)
array.push(feat, f_vol_pct)
array.push(feat, f_ret_skew)
array.push(feat, f_ret_accel)
array.push(feat, f_sma_open_approach)

// ═══ LOGISTIC → PROBA ═════════════════════════════════════════════════════
dot(coef_arr) =>
    float s = 0.0
    for i = 0 to FEAT_N - 1
        x = array.get(feat, i)
        mu = array.get(feat_mean, i)
        sc = array.get(feat_scale, i)
        z = na(x) or na(sc) or sc == 0.0 ? 0.0 : (x - mu) / sc
        s += z * array.get(coef_arr, i)
    s

logit_down = intercept_down + dot(coef_down)
logit_none = intercept_none + dot(coef_none)
logit_up   = intercept_up   + dot(coef_up)

// Numerically stable softmax
mlog = math.max(logit_down, math.max(logit_none, logit_up))
e_d = math.exp(logit_down - mlog)
e_n = math.exp(logit_none - mlog)
e_u = math.exp(logit_up - mlog)
zsum = e_d + e_n + e_u
p_down = e_d / zsum
p_none = e_n / zsum
p_up   = e_u / zsum
p_move = 1.0 - p_none
edge   = p_up - p_down

feat_ok = true
for i = 0 to FEAT_N - 1
    feat_ok := feat_ok and not na(array.get(feat, i))

long_sig = sess_ok and feat_ok and edge >= i_edge_long and p_move >= i_p_move_min and p_up >= i_p_side_min
short_sig = sess_ok and feat_ok and (-edge) >= i_edge_short and p_move >= i_p_move_min and p_down >= i_p_side_min

// ═══ PLOTS ════════════════════════════════════════════════════════════════
plot(p_up,   "P(up first)",   color = color.new(color.teal, 0), linewidth = 2)
plot(p_down, "P(down first)", color = color.new(color.maroon, 0), linewidth = 2)
plot(p_none, "P(none)",       color = color.new(color.gray, 30), linewidth = 1)
plot(i_show_move ? p_move : na, "P(move)", color = color.new(color.orange, 0), linewidth = 1)
plot(i_show_edge ? edge : na, "edge", color = color.new(color.blue, 0), linewidth = 1)
hline(0.0, "zero", color = color.new(color.gray, 70))
hline(i_edge_long, "edge long thr", color = color.new(color.teal, 70), linestyle = hline.style_dotted)
hline(-i_edge_short, "edge short thr", color = color.new(color.maroon, 70), linestyle = hline.style_dotted)

plotshape(i_show_marks and long_sig, title = "long", style = shape.triangleup,
     location = location.bottom, color = color.new(color.teal, 0), size = size.tiny)
plotshape(i_show_marks and short_sig, title = "short", style = shape.triangledown,
     location = location.top, color = color.new(color.maroon, 0), size = size.tiny)

bgcolor(long_sig ? color.new(color.teal, 92) : short_sig ? color.new(color.maroon, 92) : na)
'''


def render_side_pine(bundle: dict[str, Any] | None = None) -> str:
    """Full Pine source; optional bundle replaces the AUTO COEFFS block."""
    body = pine_body_template()
    if bundle is None:
        return body
    block = render_coeff_block(bundle)
    start = body.find(COEFF_BEGIN)
    end = body.find(COEFF_END)
    if start < 0 or end < 0:
        raise RuntimeError("coeff markers missing in pine template")
    end += len(COEFF_END)
    return body[:start] + block + body[end:]


def _fit_logistic(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    holdout_frac: float,
    purge: int,
    mode: str,
    hgb_params: dict[str, Any] | None,
) -> tuple[LogisticSidePredictor, dict[str, Any]]:
    mask = _aligned_mask(X, y)
    idx = np.flatnonzero(mask)
    if len(idx) < 80:
        raise ValueError(f"too few aligned rows for logistic side: {len(idx)}")
    Xv = X.to_numpy(dtype=float)[idx]
    yv = y.to_numpy(dtype=float)[idx].astype(int)
    train_rel, hold_rel, cut_rel = time_holdout_indices(
        len(idx), holdout_frac=holdout_frac, purge=purge
    )
    names = list(X.columns)
    model = LogisticSidePredictor()
    if mode == "distill":
        teacher = HgbTernaryPredictor(**(hgb_params or {}))
        teacher.fit(Xv[train_rel], yv[train_rel])
        soft = teacher.predict_proba(Xv[train_rel])
        model.fit_distill(Xv[train_rel], soft, feature_names=names)
        note = "distill_hgb_argmax"
    elif mode == "direct":
        model.fit(Xv[train_rel], yv[train_rel], feature_names=names)
        note = "direct_labels"
    else:
        raise ValueError(f"unknown mode={mode!r}; use 'direct' or 'distill'")

    proba = model.predict_proba(Xv[hold_rel])
    metrics = ternary_metrics(yv[hold_rel], proba)
    decisive = yv[hold_rel] != 0
    if decisive.any():
        favor_up = proba[decisive, 2] > proba[decisive, 0]
        true_up = yv[hold_rel][decisive] == 1
        metrics["first_side_hit_rate"] = float(np.mean(favor_up == true_up))
        metrics["n_decisive"] = int(decisive.sum())
    else:
        metrics["first_side_hit_rate"] = None
        metrics["n_decisive"] = 0
    meta = {
        "mode": note,
        "n_aligned": int(len(idx)),
        "n_train": int(len(train_rel)),
        "n_holdout": int(len(hold_rel)),
        "purge": int(purge),
        "holdout_cut_aligned": int(cut_rel),
        "metrics": metrics,
        "feature_names": names,
    }
    return model, meta


def export_side_pine(
    config_path: Path | str,
    *,
    out_path: Path | str | None = None,
    mode: str = "distill",
    bars: pd.DataFrame | None = None,
    write_meta: bool = True,
) -> dict[str, Any]:
    """
    Fit logistic side twin from config data and write Pine + meta JSON.

    ``mode``:
      - ``distill`` — fit HGB teacher on train, logistic on teacher hard labels
      - ``direct``  — logistic on true ATR-barrier-first labels
    """
    cfg = load_config(config_path)
    status = describe_readiness(cfg)
    if bars is None:
        if not status["ready_for_train"]:
            raise RuntimeError(f"config not ready: {status}")
        bars = load_ohlcv(cfg["data_path"])
    else:
        bars = normalize_ohlcv(bars)

    state_ids = list(cfg.get("state_ids") or list(PINE_FEATURE_IDS))
    if state_ids != list(PINE_FEATURE_IDS):
        raise ValueError(
            "export-pine currently requires DEFAULT_STATE_IDS order/set "
            f"({len(PINE_FEATURE_IDS)} features); got {len(state_ids)}"
        )

    target = _resolve_barrier_first(cfg)
    X = build_state_matrix(bars, state_ids)
    y = target.compute(bars)[target.column_name()]
    purge = int(cfg.get("purge", target.horizon))
    holdout_frac = float(cfg.get("holdout_frac", 0.2))
    hgb_params = _hgb_params(cfg)

    model, meta = _fit_logistic(
        X,
        y,
        holdout_frac=holdout_frac,
        purge=purge,
        mode=mode,
        hgb_params=hgb_params,
    )
    bundle = model.export_bundle()
    pine_src = render_side_pine(bundle)

    out = Path(out_path) if out_path else Path("pine/side_probability.pine")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(pine_src, encoding="utf-8")

    result = {
        "status": status,
        "out_path": str(out),
        "target_id": target.id,
        "horizon": target.horizon,
        "barrier_tau": target.barrier_tau,
        "mode": meta["mode"],
        "n_train": meta["n_train"],
        "n_holdout": meta["n_holdout"],
        "metrics": meta["metrics"],
        "n_features": len(bundle["feature_names"]),
    }
    if write_meta:
        meta_path = out.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        result["meta_path"] = str(meta_path)
    return result


def write_placeholder_pine(out_path: Path | str) -> Path:
    """Write neutral-coeff Pine (no data needed) for repo checkout."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_side_pine(None), encoding="utf-8")
    return out
