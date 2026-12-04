# Live side-edge (paused)

Status: **paused** — scaffold only. No CrossTrade POSTs. No secrets in git.

## Locked research protocol

- State: alphabet-84
- Barriers: `n=90`, `τ=4.5` ATR(14)
- Side: Plan A binary (decisive first-barrier rows)
- Calibration: isotonic
- Policy: `side_edge_q90` in `src/pm/policy/side_edge.py`
- Cascade entry/position heads may be trained; they are **not** live policy

## Execution stack (decided, not operated)

| Piece | Choice |
| --- | --- |
| Orders | CrossTrade → Tradovate `destination=tradovate` |
| Prop | Lucid account stub in `configs/live_lucid.yaml` |
| Open | PLACE + absolute TP/SL |
| Close | FLATTEN |
| Secrets | `CROSSTRADE_KEY`, `CROSSTRADE_WEBHOOK_URL` (env only) |

## Why paused

Lucid prop is execution-only. There is no approved independent bar feed for
alphabet-84 state in this repo. Until bar vendor + dry-run parity are decided:

1. `LiveSideEdgeRuntime.status` stays `paused_no_bar_feed`
2. `CrossTradeClient.place` / `flatten` raise
3. `allow_crosstrade_post: false` in `configs/live_lucid.yaml`

## Non-goals

- Funded automation from this repo
- Treating entry/position cascade heads as live
- Committing market data dumps or API keys
