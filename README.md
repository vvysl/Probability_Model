# Probability_Model

Open research lab: **probabilistic** forecasts of first-barrier side on a
locked ATR horizon, from **continuous alphabet-84 market state** (not discrete
pattern / indicator stacks).

## Locked protocol

| Item | Value |
|------|-------|
| State | alphabet-84 |
| Horizon / barrier | \(n=90\), \(\tau=4.5\) ATR(14) |
| Side | Plan A binary (decisive up/down first) |
| Calibration | isotonic |
| Policy | `side_edge_q90` (`src/pm/policy/side_edge.py`) |
| Cascade entry/position | trained heads only — **not** live |
| Live Lucid/CrossTrade | scaffold **paused** (no bar feed) |

See [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/LIVE_SIDE_EDGE.md](docs/LIVE_SIDE_EDGE.md).

## What this is not

- Pattern detector / TradingView indicator soup
- Quanqora research pipeline / fill contracts / live passports
- A place for paid cache dumps or secrets (repo is **public**)
- Live OMS until an independent bar feed + dry-run parity

## Layers

| Package | Role |
| --- | --- |
| `pm.bars` | OHLCV load / schema |
| `pm.state` | alphabet-84 continuous \(\mathbf{x}_t\) |
| `pm.targets` | barrier / entry_quality / position_action |
| `pm.model` | HGB default; optional LGBM; cascade bundle |
| `pm.eval` | Time splits + purge + isotonic calibration |
| `pm.policy` | `side_edge_q90` |
| `pm.train` / `pm.train_cascade` | Single-head and cascade loops |
| `pm.export` | Pine twin + `MlAlphaBundleV1` (Quanqora file exchange) |
| `pm.live` | Paused Lucid/CrossTrade scaffold |
| `pm.pipeline` | Wire layers from config |

**Invariants:** native bars = **1m**; research default symbol = **ES**; code is
asset-agnostic. Do not commit data or keys.

## Setup

```bash
cd Probability_Model
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# optional cascade backend:
# pip install -e ".[lgbm]"
pytest
python -m pm train --config configs/default.yaml
python -m pm train-cascade --config configs/default.yaml
```

Interactive train loop: [`notebooks/train.ipynb`](notebooks/train.ipynb)
(uses `data/ES_1m.csv` when present, else synthetic bars).

Requires `data_path` in config pointing at a local 1m OHLCV CSV
(`time,open,high,low,close,volume`).

## Data

Put local OHLCV under `data/` (gitignored). Export ES 1m from
Databento → CSV; do not commit caches or API keys.

## Alphabet-84 provenance

Default catalog = v1 (30) + wave-1 (13) + wave-2 (41). Wave-2 was
**reconstructed** for handoff sync because the original alphabet-84 source was
not on git. Confirm the feature list before freezing any external export.

## Pine (optional)

```bash
python -m pm export-pine --placeholder --out pine/side_probability.pine
```

Pine is a logistic twin for charting — not the live policy path.

## MlAlphaBundleV1 (Quanqora bridge)

Frozen JSON for Quanqora hyp intake — artifact exchange only, no package
import. See [docs/ML_ALPHA_BUNDLE.md](docs/ML_ALPHA_BUNDLE.md).

```bash
python -m pm export-alpha-bundle --fixture --out artifacts/ml_alpha_bundle_v1.json
# Production freeze: run train-cascade; bundle lands next to policy JSON.
```
