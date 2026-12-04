"""Version-proof deployment format for the (imputer -> scaler -> logistic regression) pipelines.

Pickled scikit-learn objects break across versions (Kaggle 1.6 vs local 1.8 - see D-014). A logistic
regression is fully described by a few vectors, so models are exported as JSON and evaluated in numpy.
"""
from __future__ import annotations

import json

import numpy as np


def export_pipeline(pipe, features: list[str], meta: dict | None = None) -> dict:
    """sklearn Pipeline(SimpleImputer(median), StandardScaler, LogisticRegression) -> plain dict."""
    steps = dict(pipe.named_steps)
    imp = next(v for k, v in steps.items() if "imputer" in k)
    sc = next(v for k, v in steps.items() if "scaler" in k)
    lr = next(v for k, v in steps.items() if "logistic" in k)
    return {
        "format": "footcore-logreg-v1", "features": list(features),
        "impute": np.asarray(imp.statistics_, float).tolist(),
        "mean": np.asarray(sc.mean_, float).tolist(), "scale": np.asarray(sc.scale_, float).tolist(),
        "coef": np.asarray(lr.coef_, float).ravel().tolist(), "intercept": float(np.ravel(lr.intercept_)[0]),
        **(meta or {}),
    }


class LinearModel:
    def __init__(self, d: dict):
        assert d.get("format") == "footcore-logreg-v1", "unknown model format"
        self.d = d
        self.features = d["features"]
        self.impute = np.array(d["impute"], float)
        self.mean = np.array(d["mean"], float)
        self.scale = np.array(d["scale"], float)
        self.coef = np.array(d["coef"], float)
        self.intercept = float(d["intercept"])

    @classmethod
    def load(cls, path: str) -> "LinearModel":
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))

    def _z(self, X: np.ndarray) -> np.ndarray:
        X = np.array(X, float)
        X = np.where(np.isfinite(X), X, self.impute[None, :])
        return (X - self.mean) / np.where(self.scale == 0, 1.0, self.scale)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = self._z(X) @ self.coef + self.intercept
        p = 1.0 / (1.0 + np.exp(-z))
        return np.stack([1 - p, p], 1)

    def contributions(self, x: np.ndarray, top: int = 5) -> list[dict]:
        """Per-feature contribution to the logit for one sample (explanation for reports)."""
        c = self._z(np.atleast_2d(x))[0] * self.coef
        idx = np.argsort(-np.abs(c))[:top]
        return [{"feature": self.features[i], "contribution": round(float(c[i]), 3)} for i in idx]
