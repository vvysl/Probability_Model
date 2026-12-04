"""
LightGBM predictors for cascade train (optional dependency).

Install via ``pip install 'pm[lgbm]'`` or ``pip install lightgbm``.
When LightGBM is unavailable, callers should fall back to HGB backends.
"""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    import lightgbm as lgb

    HAS_LIGHTGBM = True
except ImportError:  # pragma: no cover - depends on local install
    lgb = None  # type: ignore
    HAS_LIGHTGBM = False


DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 6,
    "num_leaves": 31,
    "min_child_samples": 40,
    "subsample": 0.9,
    "colsample_bytree": 0.9,
    "reg_lambda": 1.0,
    "random_state": 0,
    "verbosity": -1,
}


def require_lightgbm() -> None:
    if not HAS_LIGHTGBM:
        raise ImportError(
            "lightgbm is not installed; pip install lightgbm "
            "or use model.backend: hgb"
        )


class LgbmBinaryPredictor:
    """Labels in {0,1}; predict_proba → shape (n,) = P(y=1)."""

    def __init__(self, **params: Any) -> None:
        require_lightgbm()
        self.params = {**DEFAULT_LGBM_PARAMS, **params}
        self._clf = lgb.LGBMClassifier(**self.params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LgbmBinaryPredictor:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self._clf.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        raw = self._clf.predict_proba(X)
        classes = list(self._clf.classes_)
        if 1 not in classes:
            return np.zeros(len(X), dtype=float)
        return raw[:, classes.index(1)]


class LgbmTernaryPredictor:
    """Labels in {{-1,0,1}}; predict_proba → (n,3) columns [down, mid, up]."""

    def __init__(self, **params: Any) -> None:
        require_lightgbm()
        self.params = {**DEFAULT_LGBM_PARAMS, **params}
        self._clf = lgb.LGBMClassifier(**self.params)

    def fit(self, X: np.ndarray, y: np.ndarray) -> LgbmTernaryPredictor:
        from pm.model.labels import encode_ternary

        X = np.asarray(X, dtype=float)
        y_enc = encode_ternary(y)
        self._clf.fit(X, y_enc)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        from pm.model.labels import align_proba

        X = np.asarray(X, dtype=float)
        raw = self._clf.predict_proba(X)
        return align_proba(raw, self._clf.classes_)
