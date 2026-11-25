"""Калібрування імовірностей фішингового класу (Platt / ізотонічне), серіалізація в JSON.

Калібратор навчається на окремій calib-вибірці, яку не бачили ні навчання, ні early stopping.
Збереження в JSON (а не pickle) — безпечне завантаження й прозорість параметрів.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

_EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


@dataclass
class Calibrator:
    """Монотонне відображення сирої оцінки моделі в калібровану оцінку класу phishing."""

    method: str  # "sigmoid" | "isotonic"
    params: dict[str, Any] = field(default_factory=dict)

    def predict(self, p_raw: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(p_raw, dtype=float)
        if self.method == "sigmoid":
            z = self.params["a"] * _logit(p_raw) + self.params["b"]
            out = 1.0 / (1.0 + np.exp(-z))
        elif self.method == "isotonic":
            out = np.interp(p_raw, self.params["x"], self.params["y"])
        else:
            raise ValueError(f"unknown calibration method: {self.method}")
        return np.clip(out, _EPS, 1 - _EPS)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "params": {k: (list(v) if isinstance(v, (list, np.ndarray)) else float(v))
                                                   for k, v in self.params.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Calibrator":
        return cls(method=data["method"], params=data["params"])


def fit_calibrator(p_raw: np.ndarray, y: np.ndarray, method: str) -> Calibrator:
    """Навчає калібратор заданого методу (sigmoid | isotonic)."""
    p_raw = np.asarray(p_raw, dtype=float)
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("calibration set must contain both classes")
    if method == "sigmoid":
        lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
        lr.fit(_logit(p_raw).reshape(-1, 1), y)
        return Calibrator("sigmoid", {"a": float(lr.coef_[0, 0]), "b": float(lr.intercept_[0])})
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p_raw, y)
        return Calibrator("isotonic", {"x": iso.X_thresholds_.tolist(), "y": iso.y_thresholds_.tolist()})
    raise ValueError(f"unknown calibration method: {method}")


def select_and_fit(
    p_raw: np.ndarray, y: np.ndarray, method: str = "auto", cv_folds: int = 5, seed: int = 42,
) -> tuple[Calibrator, dict[str, float]]:
    """Для method='auto' вибирає метод за крос-валідованим Brier score на calib-вибірці.

    Returns: (калібратор, діагностика {метод: cv_brier}).
    """
    p_raw = np.asarray(p_raw, dtype=float)
    y = np.asarray(y, dtype=int)
    if method != "auto":
        return fit_calibrator(p_raw, y, method), {}
    scores: dict[str, float] = {}
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    for m in ("sigmoid", "isotonic"):
        oof = np.zeros(len(y))
        for tr, te in skf.split(p_raw, y):
            oof[te] = fit_calibrator(p_raw[tr], y[tr], m).predict(p_raw[te])
        scores[m] = float(brier_score_loss(y, oof))
    best = min(scores, key=scores.get)  # type: ignore[arg-type]
    return fit_calibrator(p_raw, y, best), scores
