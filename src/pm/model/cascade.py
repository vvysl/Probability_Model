"""
Cascade model container: side + entry + position heads.

Entry/position are trained research heads for later synchronized strategies.
Live policy remains ``side_edge_q90`` only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pm.eval.calibration import IsotonicCalibrator
from pm.policy.side_edge import SideEdgeQ90Policy


@dataclass
class CascadeModel:
    """Bundle of cascade heads + optional calibration / policy freeze."""

    side_model: Any
    entry_model: Any | None = None
    position_model: Any | None = None
    calibrator: IsotonicCalibrator | None = None
    policy: SideEdgeQ90Policy | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def predict_side_raw(self, X: np.ndarray) -> np.ndarray:
        """Raw P(up|move) from the Plan A binary side head."""
        return np.asarray(self.side_model.predict_proba(X), dtype=float)

    def predict_side_calibrated(self, X: np.ndarray) -> np.ndarray:
        raw = self.predict_side_raw(X)
        if self.calibrator is None:
            return raw
        return self.calibrator.predict(raw)

    def predict_entry(self, X: np.ndarray) -> np.ndarray | None:
        if self.entry_model is None:
            return None
        return np.asarray(self.entry_model.predict_proba(X), dtype=float)

    def predict_position_proba(self, X: np.ndarray) -> np.ndarray | None:
        if self.position_model is None:
            return None
        return np.asarray(self.position_model.predict_proba(X), dtype=float)

    def decide_side_edge(self, X: np.ndarray) -> dict[str, np.ndarray]:
        if self.policy is None:
            raise RuntimeError("CascadeModel.policy is not set")
        p = self.predict_side_calibrated(X)
        return self.policy.decide_many(p)

    def to_meta(self) -> dict[str, Any]:
        out = dict(self.meta)
        if self.calibrator is not None:
            out["calibration"] = self.calibrator.to_dict()
        if self.policy is not None:
            out["policy"] = self.policy.to_dict()
        out["heads"] = {
            "side": self.side_model is not None,
            "entry": self.entry_model is not None,
            "position": self.position_model is not None,
        }
        return out
