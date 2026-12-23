# Probability_Model

Open-source part of a personal quantitative research lab: data loading, futures roll handling,
features, labels, time-series validation and evaluation for 1-minute futures and crypto perpetuals.

Strategies, trading rules and research scripts are **not** in this repository.

## Status (2026-12-21)

Restructured 2026-12-21. Research history 2026-12-09…21 (~70 studies, >100 trials) was archived
privately. Library layout and migration status: [ARCHITECTURE.md](ARCHITECTURE.md).

| Package | What |
|---|---|
| `pm.data` | bar loaders, contract-roll removal, tick trades -> 1m bars + flow, trading windows |
| `pm.validate` | walk-forward and combinatorial purged CV |
| `pm.backtest` | one execution engine: next-bar fills, stops, costs, funding, window exits |
| `pm.stats` | Sharpe with SE, probabilistic and deflated Sharpe, PBO, bootstrap, trial log |
| `pm.features`, `pm.state`, `pm.targets` | features and labels (being consolidated) |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,lgbm]"
pytest
```

Data are local and never committed (`data/` is ignored). Futures bars must be loaded through
`pm.rolls.remove_rolls`: the continuous 1-minute series contains contract-roll jumps.

## License

MIT
