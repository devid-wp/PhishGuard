"""Політика рішень: Legitimate / Phishing / Uncertain і рівні ризику.

Два пороги над каліброваною оцінкою p = P_model(phishing):
    p <= t_low   -> legitimate
    p >= t_high  -> phishing
    інакше       -> uncertain

Пороги НЕ задаються вручну: вони обчислюються на calib-вибірці так, щоб верхня межа Вілсона
для частки помилок у відповідній зоні не перевищувала цільове значення, при максимальному покритті.
Самі ЦІЛІ (max_error_*) — параметри політики, які обирає й обґрунтовує автор.
Оцінка p — це калібрований бал моделі на розподілі даних набору, а не гарантована
ймовірність реальної загрози.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from statistics import NormalDist

LEGIT, PHISH, UNCERTAIN = "legitimate", "phishing", "uncertain"
RISK_BY_DECISION = {LEGIT: "low", UNCERTAIN: "medium", PHISH: "high"}


def wilson_upper(errors: np.ndarray | float, n: np.ndarray | float, confidence: float = 0.95) -> np.ndarray:
    """Верхня межа інтервалу Вілсона для частки (односторонній, рівень `confidence`)."""
    z = NormalDist().inv_cdf(confidence)
    errors = np.asarray(errors, dtype=float)
    n = np.asarray(n, dtype=float)
    phat = errors / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n))
    return (centre + margin) / denom


@dataclass(frozen=True)
class RiskPolicy:
    t_low: float | None    # None => відповідь «legitimate» недоступна
    t_high: float | None   # None => відповідь «phishing» недоступна
    max_error_legitimate: float
    max_error_phishing: float
    confidence: float
    zone_collapsed: bool = False  # зони перекрилися -> зону невизначеності прибрано

    def decide(self, p: np.ndarray | float) -> np.ndarray:
        """Векторно повертає масив рядків: legitimate | phishing | uncertain."""
        p = np.atleast_1d(np.asarray(p, dtype=float))
        out = np.full(p.shape, UNCERTAIN, dtype=object)
        if self.zone_collapsed and self.t_low is not None and self.t_high is not None:
            out[:] = np.where(p >= self.t_high, PHISH, LEGIT)
            return out
        if self.t_low is not None:
            out[p <= self.t_low] = LEGIT
        if self.t_high is not None:
            out[p >= self.t_high] = PHISH
        return out

    @staticmethod
    def risk_level(decision: str) -> str:
        return RISK_BY_DECISION[decision]

    def to_dict(self) -> dict[str, Any]:
        return {
            "t_low": self.t_low, "t_high": self.t_high,
            "max_error_legitimate": self.max_error_legitimate,
            "max_error_phishing": self.max_error_phishing,
            "confidence": self.confidence, "zone_collapsed": self.zone_collapsed,
            "risk_levels": RISK_BY_DECISION,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "RiskPolicy":
        return cls(d["t_low"], d["t_high"], d["max_error_legitimate"], d["max_error_phishing"],
                   d["confidence"], d.get("zone_collapsed", False))


def _best_cutoff(
    sorted_scores: np.ndarray, is_error: np.ndarray, max_error: float, confidence: float,
) -> float | None:
    """Серед префіксів відсортованих оцінок знаходить найбільший за обсягом, де
    Wilson-upper(помилки/обсяг) <= max_error. Межі розглядаються лише між різними значеннями оцінки
    (однакові оцінки не розділяються). Повертає оцінку-межу або None."""
    n = len(sorted_scores)
    if n == 0:
        return None
    k = np.arange(1, n + 1)
    cum_err = np.cumsum(is_error)
    boundary = np.ones(n, dtype=bool)
    boundary[:-1] = sorted_scores[:-1] != sorted_scores[1:]
    ok = boundary & (wilson_upper(cum_err, k, confidence) <= max_error)
    if not ok.any():
        return None
    return float(sorted_scores[np.flatnonzero(ok)[-1]])


def fit_policy(
    p_cal: np.ndarray, y: np.ndarray, *, max_error_legitimate: float, max_error_phishing: float,
    confidence: float = 0.95,
) -> RiskPolicy:
    """Обчислює t_low і t_high на calib-вибірці (p_cal — калібрований бал phishing, y: 1=phishing)."""
    p = np.asarray(p_cal, dtype=float)
    y = np.asarray(y, dtype=int)

    desc = np.argsort(-p, kind="stable")
    t_high = _best_cutoff(p[desc], (y[desc] == 0).astype(int), max_error_phishing, confidence)
    asc = np.argsort(p, kind="stable")
    t_low = _best_cutoff(p[asc], (y[asc] == 1).astype(int), max_error_legitimate, confidence)

    collapsed = False
    if t_low is not None and t_high is not None and t_low >= t_high:
        mid = (t_low + t_high) / 2
        t_low = t_high = mid
        collapsed = True
    return RiskPolicy(t_low, t_high, max_error_legitimate, max_error_phishing, confidence, collapsed)


def sensitivity_table(
    p_cal: np.ndarray, y: np.ndarray, targets: list[float], confidence: float,
) -> pd.DataFrame:
    """Для набору цілей помилки показує пороги та покриття на calib-вибірці.

    Допомагає автору обрати й ОБҐРУНТУВАТИ цільові значення політики.
    """
    p = np.asarray(p_cal, dtype=float)
    rows = []
    for t in targets:
        pol = fit_policy(p, y, max_error_legitimate=t, max_error_phishing=t, confidence=confidence)
        dec = pol.decide(p)
        rows.append({
            "target_error": t, "t_low": pol.t_low, "t_high": pol.t_high,
            "coverage": float((dec != UNCERTAIN).mean()),
            "uncertain_share": float((dec == UNCERTAIN).mean()),
            "zone_collapsed": pol.zone_collapsed,
        })
    return pd.DataFrame(rows)
