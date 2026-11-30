PM Side Probability — TradingView Pine v6
=========================================

File: pine/side_probability.pine

What it shows
  P(up first), P(down first), P(none)   — ATR-barrier first head twin
  P(move) = 1 − P(none)
  edge    = P(up) − P(down)
  long/short marks when edge / P(move) / P(side) clear input thresholds

Chart
  Native research bars = 1m
  Session clock = Europe/Warsaw (Quanqora canon)

Bake fitted coeffs (needs local OHLCV in config.data_path)
  python -m pm export-pine --config configs/local_es.yaml --mode distill
  python -m pm export-pine --config configs/local_es.yaml --mode direct

Neutral placeholder (repo default)
  python -m pm export-pine --placeholder --out pine/side_probability.pine

Notes
  HGB/LightGBM cannot run in TV — logistic twin only.
  Thresholds are a consumption layer, not part of training.
  ret_skew in Pine is a 3rd-moment proxy (Python uses pandas skew).
  session_vol_frac uses last completed same-session volume (not full hist median).
