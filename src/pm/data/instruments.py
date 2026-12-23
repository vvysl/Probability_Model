"""Per-instrument constants for BBO features, targets and execution costs.

tick        : minimum price increment (points)
jump_pts    : 1s mid change treated as roll/bad tick, not volatility
ret_clip    : 1m close-change clip (points) for RV targets/features
fee_rt      : commission + exchange fees per round trip (points); assumption
slip_tick   : extra slippage used in sensitivity (points, = 1 tick)
point_value : USD per 1.00 price point per contract
"""

from __future__ import annotations

INSTRUMENTS: dict[str, dict[str, float]] = {
    "ES": {"tick": 0.25, "jump_pts": 15.0, "ret_clip": 15.0, "fee_rt": 0.10, "slip_tick": 0.25,
           "point_value": 50.0},
    "NQ": {"tick": 0.25, "jump_pts": 60.0, "ret_clip": 60.0, "fee_rt": 0.25, "slip_tick": 0.25,
           "point_value": 20.0},
    "CL": {"tick": 0.01, "jump_pts": 1.0, "ret_clip": 1.5, "fee_rt": 0.005, "slip_tick": 0.01,
           "point_value": 1000.0},
}


def spec(root: str) -> dict[str, float]:
    try:
        return INSTRUMENTS[root]
    except KeyError as e:
        raise KeyError(f"no instrument spec for {root!r}; add it to pm.data.instruments") from e
