"""A priori alphabet windows — bar counts, not tuned on E.

Wave-1 values match Quanqora alphabet/params lineage (reimplemented; no import).
Wave-2 windows likewise a priori. Alphabet-84 feature *list* was reconstructed
for handoff sync (sources missing from git); treat WAVE2_STATE_IDS as provisional
until the architect confirms the authoritative mapping.
"""

from __future__ import annotations

ATR_N = 14
W_YZ = 48
K_SHORT = 12
K_LONG = 48
H_RET = 6
W_SKEW = 48
W_CORR = 24
# Alphabet used 1440 on 5m (~5 sessions). On 1m that is only ~1 day; keep 1440
# as a priori day-scale window (exact CDF is chunked in compute).
W_VOL_PCT = 1440
N_MA = 20
W_SESSION_VOL_HIST = 40

# --- wave-2 (Quanqora KEEP / Expansion C lineage; a priori) ---
N_ATR_SLOPE = 100
H_RET_SLOW = 24
W_BAR_ANATOMY = 12
H_HTF = 12
W_HTF_ATR = 14
N_ER = 20
W_AUTOCORR = 48
W_HURST = 64
W_ROLL = 48
W_VPIN = 48
W_TREND_REG = 40
W_SWING = 40
W_RV_SHORT = 10
W_RV_LONG = 40
W_VOV = 40
W_SEMI = 40
OR_MINUTES = 30
W_BREAKOUT_RANGE = 20
FIB_LEVELS = (0.382, 0.5, 0.618)
VR_Q = 4
W_VR = 48
W_AGE_LOOKBACK = 120
W_TOD_HIST = 20
W_BURST = 20
BURST_Z = 2.0
W_JUMP = 48
JUMP_K = 3.0
AUTOCORR_LAGS = (1, 2, 5)
W_PRESSURE = 24
OVERNIGHT_SIDS = frozenset({"off_session", "asia"})
