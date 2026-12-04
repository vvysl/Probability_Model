# MlAlphaBundleV1 — ML → Quanqora artifact exchange

Bridge **P1** export: Probability_Model freezes the calibrated `side_edge_q90`
barrier-bet regularity as a small JSON artifact. Quanqora **reads the file**
into a hypothesis / detector scaffold — there is **no package import** either
direction.

## Where it lives

| Piece | Path |
| --- | --- |
| Schema + writer | `src/pm/export/ml_alpha_bundle.py` |
| Package exports | `pm.export` (`build_*`, `validate_*`, `write_*`, `load_*`) |
| Cascade wiring | `train-cascade` writes `artifacts/.../ml_alpha_bundle_v1.json` next to policy/metrics |
| CLI | `python -m pm export-alpha-bundle` |
| Sample fixture | `tests/fixtures/ml_alpha_bundle_v1_minimal.json` |

Filename: **`ml_alpha_bundle_v1.json`**.

## Locked baselines recorded in every bundle

Declared under `ml_baselines` **and** mirrored in `label` / `model.policy`:

- alphabet-84 (`state.alphabet_id = pm_alphabet84_v1`)
- `n_bars = 90`, `barrier_tau = 4.5`, `atr_period = 14`
- policy `side_edge_q90` (quantile 0.90) + isotonic calibration
- `protocol_id = side_edge_q90_n90_tau4p5`

Quanqora FIT may tune n / τ / threshold later; these ML values are the
**starting baseline**, not a blank slate. `threshold_value` itself is the
frozen train/dev q90 edge number from a real cascade run (never re-fit on OOS).

## What is / is not in the JSON

**In:** protocol metadata, ordered `feature_ids`, optional Quanqora lineage map
(shared ids → KEEP name; PM-only → `null`), label geometry, policy freeze,
event/barrier/cost ids, deferred cascade flags.

**Not in:** model weights, bar CSV, secrets, CrossTrade credentials, large
dumps. Weight files stay as sibling artifact **refs** (`cascade_model.joblib`,
`isotonic_side.joblib`) when produced by `train-cascade`.

## How Quanqora consumes it

1. Copy / sync `ml_alpha_bundle_v1.json` into a hyp shelf (e.g.
   `research/hypotheses/ml_side_edge_es_m1/`).
2. Detector loads the JSON, arms on `event_detector.trigger = policy_fire`
   when calibrated edge ≥ frozen `threshold_value`.
3. Exits follow `barriers_as_exits` (τ ATR / τ ATR / n). Fill + cost schedule
   ids in the bundle match Quanqora research tariffs; engine owns Fill —
   detector must not write trades.
4. Promote through SPEC → RAW → confirm → FIT → LOCK → … as a normal hyp;
   do not remine alphabet filters under FIT.

PM does not import Quanqora. Quanqora does not `pip install` PM for the
bridge — only the exchanged artifact (+ separately shared weight refs if the
detector scores live features the same way).

## CLI

```bash
# After train-cascade (preferred — threshold comes from fitted policy):
python -m pm train-cascade --config configs/default.yaml --artifacts artifacts/cascade
# → artifacts/cascade/ml_alpha_bundle_v1.json

# Or rebuild JSON from a saved policy freeze + config baselines:
python -m pm export-alpha-bundle \
  --config configs/default.yaml \
  --from-policy artifacts/cascade/policy_side_edge_q90.json \
  --out artifacts/ml_alpha_bundle_v1.json

# Minimal sample (tests / wiring check; not a production freeze):
python -m pm export-alpha-bundle --fixture --out /tmp/ml_alpha_bundle_v1.json
```

## Explicit non-goals (this export)

- Live CrossTrade / Lucid automation
- Committing secrets or paid bar caches
- Treating cascade entry/position as live policy (`deferred.* = false` stay false)
