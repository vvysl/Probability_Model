"""Continuous state catalogs: v1 (A–E) + alphabet wave-1 + wave-2 = alphabet-84."""

from __future__ import annotations

from pm.state.alphabet_wave1 import WAVE1_STATE_IDS
from pm.state.alphabet_wave2 import WAVE2_STATE_IDS

# Ordered default feature set for configs / training (blocks A–E).
V1_STATE_IDS: tuple[str, ...] = (
    # A — price movement (return / ATR14)
    "ret_atr_1",
    "ret_atr_3",
    "ret_atr_5",
    "ret_atr_15",
    "ret_atr_30",
    "ret_atr_60",
    # B — volatility
    "atr_14",
    "atr_60",
    "atr_240",
    "atr_ratio_14_60",
    "atr_ratio_60_240",
    "rv_14",
    "rv_60",
    # C — candle structure
    "body_atr",
    "upper_wick_atr",
    "lower_wick_atr",
    "range_atr",
    "close_pos",
    "dir_consist_15",
    # D — trend
    "dist_ema_10",
    "dist_ema_30",
    "dist_ema_60",
    "ema_slope_10",
    "ema_slope_60",
    "eff_30",
    # E — volume (relative only; no raw volume)
    "rvol_5",
    "rvol_30",
    "vol_z_60",
    "vol_chg",
    "vol_x_ret",
)

assert len(V1_STATE_IDS) == 30
assert len(WAVE1_STATE_IDS) == 13
assert len(WAVE2_STATE_IDS) == 41

# Legacy tip catalog (pre-handoff): v1 + alphabet wave-1.
LEGACY_43_STATE_IDS: tuple[str, ...] = V1_STATE_IDS + WAVE1_STATE_IDS
assert len(LEGACY_43_STATE_IDS) == 43

# Handoff locked state: alphabet-84 (v1 + wave-1 + reconstructed wave-2).
ALPHABET84_STATE_IDS: tuple[str, ...] = (
    V1_STATE_IDS + WAVE1_STATE_IDS + WAVE2_STATE_IDS
)
assert len(ALPHABET84_STATE_IDS) == 84

# Default train matrix = alphabet-84.
DEFAULT_STATE_IDS: tuple[str, ...] = ALPHABET84_STATE_IDS
