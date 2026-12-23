# Architecture (target)

Principles borrowed from open quant practice: one data layer and declarative features (Microsoft Qlib),
purged / combinatorial cross-validation and deflated Sharpe (López de Prado, *Advances in Financial ML*;
Bailey & López de Prado), one engine for backtest, paper and live (Nautilus Trader, QuantConnect Lean),
strict holdouts judged by live results (Numerai), multiple-testing thresholds (Harvey, Liu & Zhu).

```
src/pm/
  data/       loaders (futures 1m, crypto perps, exchange archives), roll removal, calendars, data manifest
  features/   one registry; same code for history and live, causal by construction (tested)
  labels/     barrier, horizon and trade-outcome labels
  validate/   walk-forward with purge and embargo, CPCV
  backtest/   one engine: costs, slippage, funding, trading-window rules, sizing
  stats/      Sharpe with confidence intervals, deflated Sharpe, PBO, bootstrap, trial counter
  live/       broker adapters (paper first), parity checks against the backtest
```

Research (private, not in this repository) uses only this library: one folder per study with a
hypothesis written before the first run, a variant budget, a single opening of the holdout per idea,
and every opening logged in a trial registry.

## Status (2026-12-21)

| Package | State |
|---|---|
| `pm.data` | done: futures 1m with roll removal, perpetual bars and funding, tick trades -> 1m bars and flow (Bybit, Binance readers), trading-window masks |
| `pm.validate` | done: purge + embargo by label end time, walk-forward (yearly), CPCV |
| `pm.backtest` | done: next-bar fills, intrabar stops with gap fills, costs (fixed + bps), funding, window exits; reproduces the private hold-rule simulator trade for trade on NQ and CL |
| `pm.stats` | done: Sharpe with SE, PSR, deflated Sharpe, PBO (CSCV), block bootstrap, trial log |
| `pm.features` | partial: `vol`; the older `pm.state` and `pm.targets` packages are still used and move here next |
| `pm.live` | not started: paper/broker adapters with parity checks |

Removed: the alphabet-84 pipeline (config-driven training, cascade, Pine export, side-edge policy, CLI).

## Next

1. Move `pm.state` / `pm.targets` into `pm.features` / `pm.labels` with a feature registry and causality tests.
2. Live adapters (paper first) built on `pm.backtest` semantics, with daily parity against the backtest.
