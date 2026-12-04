"""Isotonic probability calibration for Plan A binary side."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression


@dataclass
class IsotonicCalibrator:
    """
    Fit isotonic regression mapping raw scores → calibrated P(y=1).

    For Plan A binary side, ``y`` is 1=up_first, 0=down_first on decisive rows.
    """

    y_min: float = 0.0
    y_max: float = 1.0
    out_of_bounds: str = "clip"

    def __post_init__(self) -> None:
        self._iso = IsotonicRegression(
            y_min=self.y_min,
            y_max=self.y_max,
            increasing=True,
            out_of_bounds=self.out_of_bounds,
        )
        self._fitted = False

    def fit(self, scores: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
        s = np.asarray(scores, dtype=float)
        yy = np.asarray(y, dtype=float)
        mask = np.isfinite(s) & np.isfinite(yy)
        if mask.sum() < 20:
            raise ValueError(f"too few rows to fit isotonic: {int(mask.sum())}")
        self._iso.fit(s[mask], yy[mask])
        self._fitted = True
        return self

    def predict(self, scores: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("IsotonicCalibrator is not fitted")
        s = np.asarray(scores, dtype=float)
        out = np.full(s.shape, np.nan, dtype=float)
        mask = np.isfinite(s)
        if mask.any():
            out[mask] = self._iso.predict(s[mask])
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": "isotonic",
            "fitted": self._fitted,
            "y_min": self.y_min,
            "y_max": self.y_max,
            "out_of_bounds": self.out_of_bounds,
            "n_thresholds": int(len(getattr(self._iso, "X_thresholds_", [])))
            if self._fitted
            else 0,
        }


def fit_isotonic(scores: np.ndarray, y: np.ndarray) -> IsotonicCalibrator:
    return IsotonicCalibrator().fit(scores, y)
