# Architecture — Probability_Model

## Goal

At each bar \(t\), map a continuous market state \(\mathbf{x}_t\) (alphabet-84)
to calibrated first-barrier side probabilities on locked horizon
\(n=90\), \(\tau=4.5\cdot\mathrm{ATR}_{14}\), then optionally gate trades with
`side_edge_q90`.

This is **not** a pattern library. Features are continuous, causally available
state variables (“market constants”), not discrete indicator events.

## Locked protocol (handoff)

| Item | Value |
|------|-------|
| State | alphabet-84 (`pm.state.catalog.ALPHABET84_STATE_IDS`) |
| Target | `atr_barrier_first` (Plan A binary side on decisive rows) |
| Horizon / barrier | \(n=90\), \(\tau=4.5\) |
| Calibration | isotonic (`pm.eval.calibration`) |
| Live policy | `side_edge_q90` (`pm.policy.side_edge`) |
| Cascade entry / position | trained research heads only — **not** live |
| Live OMS | Lucid/CrossTrade scaffold **paused** (no bar feed) |

## Layers

```
data/ (local, gitignored)
  → bars          normalize OHLCV
    → state         continuous x_t  (alphabet-84)
      → targets       y_t           (barrier / entry / position)
        → model         Predictor     (HGB default; LGBM optional)
          → calibration isotonic on Plan A side
            → policy      side_edge_q90
              → artifacts/    run outputs (gitignored)
```

| Layer | Responsibility | Must not |
|-------|----------------|----------|
| `bars` | Load/normalize OHLCV schema | Invent features or labels |
| `state` | Continuous \(\mathbf{x}_t\) from past only | Discrete pattern flags; look-ahead; Quanqora import |
| `targets` | Outcomes on horizons \(h\) | Bake live OMS into labels |
| `model` | \(P(y \mid x)\) + cascade bundle | Own data I/O or eval splits |
| `eval` | Time-safe splits + isotonic calibration | Random K-fold; re-fit policy on OOS |
| `policy` | Frozen edge gate | Retrain threshold on confirmation windows |
| `live` | Paused Lucid/CrossTrade scaffold | POST orders without bar-feed gate |
| `export` | Pine twin + `MlAlphaBundleV1` JSON | Quanqora package import; weight dumps in bundle |
| `pipeline` | Wire layers from config | Hard-code horizons/constants |

## Contracts

### Bars

Columns: `time, open, high, low, close, volume` (UTC). Index monotonic
increasing. **Native timeframe is always 1m** (horizons counted in 1m bars).
Symbol is a config parameter (research default `ES`); package code stays
asset-agnostic. Local files under `data/` only — never commit paid caches.

### StateVar — alphabet-84

- Stable string `id`
- `compute(bars) -> Series | DataFrame` aligned to bars index
- Uses only information available at or before each \(t\) (incl. warmup NaNs)
- Catalog:

| Block | Count | Source |
|-------|------:|--------|
| A–E v1 | 30 | `V1_STATE_IDS` |
| F wave-1 | 13 | Quanqora Core A subset (reimplemented) |
| G wave-2 | 41 | **Reconstructed** KEEP/Expansion-C lineage (reimplemented) |
| **Total** | **84** | `ALPHABET84_STATE_IDS` |

**Provenance note:** the original alphabet-84 feature list was not present on
any git tip / branch / store artifact when this handoff sync landed. Wave-2 is
a best-effort reconstruction from Quanqora KEEP formulas (no package import).
Confirm ids with the architect before freezing a bridge export.

Legacy 43-id tip remains available as `LEGACY_43_STATE_IDS`.

### TargetSpec

**Primary:** `atr_barrier_first` with \(n=90\), \(\tau=4.5\):

\[
y_t \in \{\text{up first},\ \text{down first},\ \text{none}\}
\]

**Plan A binary side** (train / policy): drop `none`; map up→1, down→0;
calibrate \(p=\widehat{P}(\text{up}\mid\text{move})\); edge \(=|p-0.5|\).

**Cascade research heads (not live):**

- `entry_quality` — clean decisive first-barrier path
- `position_action` — early trail / hold / cut on barrier geometry

Also registered: `atr_barrier_touch`; `ternary_displacement` (legacy).

### Policy — `side_edge_q90`

Trade only when \(|p-0.5| \ge\) empirical q90 of edge on the train/dev slice;
threshold is then **frozen**. Direction = \(\mathrm{sign}(p-0.5)\).

### Cascade train

`python -m pm train-cascade --config configs/default.yaml`

Builds `CascadeModel` (side + entry + position) with isotonic side calibration
and a frozen `SideEdgeQ90Policy`. Entry/position stay research-only.

### Predictor backends

- Default: `HistGradientBoosting*` (`backend: hgb`)
- Optional: LightGBM (`backend: lgbm`, extra `pm[lgbm]`)

### Eval

- Time-ordered holdout + purge/embargo for overlapping labels
- Isotonic calibration fit on train-slice scores only

## Live scaffold

See [`docs/LIVE_SIDE_EDGE.md`](docs/LIVE_SIDE_EDGE.md) and
`configs/live_lucid.yaml`. CrossTrade client refuses POST while paused.

## Pine export (side consumption)

TradingView cannot host HGB/LGBM. `pm.export.pine_side` fits a multinomial
logistic twin (legacy ternary path). Prefer cascade + isotonic artifacts for
research; Pine is optional visualization only — not OMS.

## MlAlphaBundleV1 (Quanqora bridge)

`pm.export.ml_alpha_bundle` writes a frozen JSON description of the calibrated
`side_edge_q90` protocol (`n=90`, `τ=4.5`, alphabet-84, isotonic, q90
threshold). `train-cascade` emits `ml_alpha_bundle_v1.json` beside policy
metrics; CLI: `python -m pm export-alpha-bundle`. Quanqora consumes the file by
artifact exchange — **no** package import. See
[`docs/ML_ALPHA_BUNDLE.md`](docs/ML_ALPHA_BUNDLE.md).

## Explicitly out of scope

- Quanqora fill contracts / passports / package import
- Committing secrets or market data dumps
- Live CrossTrade until independent bar feed + dry-run parity
- Treating cascade entry/position as live policy
