"""
Plan A binary side-edge policy: trade only high |p − 0.5| sequential barrier bets.

Locked protocol: ``side_edge_q90`` — fire when edge ≥ empirical q90 of |edge|
fitted on a train/dev window, then frozen (never re-fit on OOS).

``p`` is calibrated P(up | move) under Plan A binary side (decisive first-barrier
outcomes only). Direction = sign(p − 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


POLICY_ID = "side_edge_q90"


def edge_from_p_up(p_up: np.ndarray | float) -> np.ndarray:
    """edge = |p_up − 0.5|."""
    p = np.asarray(p_up, dtype=float)
    return np.abs(p - 0.5)


def fit_edge_quantile_threshold(
    p_up: np.ndarray,
    *,
    quantile: float = 0.90,
) -> float:
    """
    Fit frozen edge threshold as empirical quantile of |p − 0.5|.

    ``p_up`` should be calibrated probabilities on the train/dev slice used to
    lock the policy — not OOS.
    """
    if not 0.0 < quantile < 1.0:
        raise ValueError("quantile must be in (0, 1)")
    edges = edge_from_p_up(p_up)
    edges = edges[np.isfinite(edges)]
    if edges.size < 10:
        raise ValueError(f"too few finite edges to fit q{quantile}: {edges.size}")
    return float(np.quantile(edges, quantile))


@dataclass(frozen=True)
class SideEdgeDecision:
    fire: bool
    direction: int  # +1 long / −1 short / 0 flat
    p_up: float
    edge: float
    threshold: float
    policy_id: str = POLICY_ID


@dataclass
class SideEdgeQ90Policy:
    """Frozen q90 side-edge gate."""

    threshold_value: float
    quantile: float = 0.90
    policy_id: str = POLICY_ID

    def decide(self, p_up: float) -> SideEdgeDecision:
        p = float(p_up)
        if not np.isfinite(p):
            return SideEdgeDecision(
                fire=False,
                direction=0,
                p_up=p,
                edge=float("nan"),
                threshold=self.threshold_value,
                policy_id=self.policy_id,
            )
        edge = float(abs(p - 0.5))
        fire = edge >= self.threshold_value
        if not fire:
            direction = 0
        else:
            direction = 1 if p >= 0.5 else -1
        return SideEdgeDecision(
            fire=fire,
            direction=direction,
            p_up=p,
            edge=edge,
            threshold=self.threshold_value,
            policy_id=self.policy_id,
        )

    def decide_many(self, p_up: np.ndarray) -> dict[str, np.ndarray]:
        p = np.asarray(p_up, dtype=float)
        edge = edge_from_p_up(p)
        fire = np.isfinite(edge) & (edge >= self.threshold_value)
        direction = np.zeros(len(p), dtype=int)
        direction[fire & (p >= 0.5)] = 1
        direction[fire & (p < 0.5)] = -1
        return {
            "fire": fire,
            "direction": direction,
            "p_up": p,
            "edge": edge,
            "threshold": np.full(len(p), self.threshold_value, dtype=float),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "quantile": self.quantile,
            "threshold_value": float(self.threshold_value),
            "edge_def": "abs(p_up - 0.5)",
            "direction_rule": "sign(p_up - 0.5)",
        }

    @classmethod
    def from_probs(
        cls,
        p_up_train: np.ndarray,
        *,
        quantile: float = 0.90,
    ) -> SideEdgeQ90Policy:
        thr = fit_edge_quantile_threshold(p_up_train, quantile=quantile)
        return cls(threshold_value=thr, quantile=quantile)


def apply_side_edge_q90(
    p_up: np.ndarray | float,
    threshold_value: float,
) -> SideEdgeDecision | dict[str, np.ndarray]:
    """Convenience wrapper around ``SideEdgeQ90Policy``."""
    policy = SideEdgeQ90Policy(threshold_value=float(threshold_value))
    if np.ndim(p_up) == 0:
        return policy.decide(float(p_up))
    return policy.decide_many(np.asarray(p_up, dtype=float))
