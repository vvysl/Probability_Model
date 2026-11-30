"""Multinomial logistic side head — Pine-exportable twin of the ternary HGB side."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pm.model.labels import align_proba, decode_ternary, encode_ternary


DEFAULT_LOGISTIC_PARAMS: dict[str, Any] = {
    "max_iter": 2000,
    "C": 1.0,
    "solver": "lbfgs",
    "random_state": 0,
    "class_weight": "balanced",
}


class LogisticSidePredictor:
    """
    Labels in {{-1, 0, 1}}; ``predict_proba`` → (n, 3) = [P_down, P_none, P_up].

    Features are z-scored with a fitted ``StandardScaler`` so coefficients are
    Pine-portable (mean / scale baked beside coef / intercept).
    """

    def __init__(self, **logit_params: Any) -> None:
        params = {**DEFAULT_LOGISTIC_PARAMS, **logit_params}
        # sklearn ≥1.5 uses multi_class implicitly for multinomial via multinomial loss
        self.params = params
        self._scaler = StandardScaler()
        self._clf = LogisticRegression(**params)
        self.feature_names: list[str] = []

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        feature_names: list[str] | None = None,
    ) -> LogisticSidePredictor:
        X = np.asarray(X, dtype=float)
        y_enc = encode_ternary(y)
        if feature_names is not None:
            if len(feature_names) != X.shape[1]:
                raise ValueError("feature_names length must match X columns")
            self.feature_names = list(feature_names)
        else:
            self.feature_names = [f"f{i}" for i in range(X.shape[1])]
        Xs = self._scaler.fit_transform(X)
        self._clf.fit(Xs, y_enc)
        return self

    def fit_distill(
        self,
        X: np.ndarray,
        soft_proba: np.ndarray,
        *,
        feature_names: list[str] | None = None,
        temperature: float = 1.0,
    ) -> LogisticSidePredictor:
        """
        Distill a teacher proba matrix (n, 3) in [down, none, up] order.

        Uses hard argmax labels from the teacher (stable for small n); soft
        targets can be layered later if needed.
        """
        soft = np.asarray(soft_proba, dtype=float)
        if soft.ndim != 2 or soft.shape[1] != 3:
            raise ValueError("soft_proba must be shape (n, 3)")
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        # temperature on logits≈log(p); flatten then renorm
        logits = np.log(np.clip(soft, 1e-12, 1.0)) / float(temperature)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        soft_t = exp / exp.sum(axis=1, keepdims=True)
        y_hard = soft_t.argmax(axis=1)  # 0/1/2
        y = decode_ternary(y_hard)
        return self.fit(X, y, feature_names=feature_names)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        Xs = self._scaler.transform(X)
        raw = self._clf.predict_proba(Xs)
        return align_proba(raw, self._clf.classes_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        enc = np.argmax(proba, axis=1)
        return decode_ternary(enc)

    def export_bundle(self) -> dict[str, Any]:
        """Serialize scaler + multinomial coefficients for Pine baking."""
        clf = self._clf
        # sklearn stores coef_ as (n_classes, n_features) for multinomial
        classes = [int(c) for c in clf.classes_]  # encoded 0/1/2
        coef = np.asarray(clf.coef_, dtype=float)
        intercept = np.asarray(clf.intercept_, dtype=float)
        # Reorder to [down=0, none=1, up=2] rows
        order = [classes.index(i) if i in classes else None for i in (0, 1, 2)]
        n_feat = coef.shape[1]
        coef_ordered = np.zeros((3, n_feat), dtype=float)
        intercept_ordered = np.zeros(3, dtype=float)
        for row, src in enumerate(order):
            if src is None:
                continue
            coef_ordered[row] = coef[src]
            intercept_ordered[row] = intercept[src]
        return {
            "feature_names": list(self.feature_names),
            "mean": self._scaler.mean_.astype(float).tolist(),
            "scale": self._scaler.scale_.astype(float).tolist(),
            "coef": coef_ordered.tolist(),  # [down, none, up] × features
            "intercept": intercept_ordered.tolist(),
            "class_order": ["down", "none", "up"],
            "params": dict(self.params),
        }
