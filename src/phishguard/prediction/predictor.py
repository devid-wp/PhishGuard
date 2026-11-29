"""Інференс для одного URL: ознаки -> модель -> калібрування -> рішення -> (SHAP).

Жодних мережевих запитів: аналізується лише рядок.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from phishguard.bundle import ModelBundle, load_bundle
from phishguard.explainability.shap_values import explain_local
from phishguard.features.normalize import normalize_url
from phishguard.risk.policy import RiskPolicy

DISCLAIMER = (
    "Оцінка — калібрований бал моделі, навченої на наборі PhiUSIIL за рядком URL; це не "
    "гарантована ймовірність загрози. Система не завантажує сторінку й не є засобом захисту."
)


class PhishGuardPredictor:
    """Обгортка над ModelBundle для API та скриптів."""

    def __init__(self, bundle: ModelBundle, *, max_url_length: int = 2048, top_k: int = 8) -> None:
        self.bundle = bundle
        self.max_url_length = max_url_length
        self.top_k = top_k

    @classmethod
    def from_dir(cls, model_dir: str | Path, **kwargs: Any) -> "PhishGuardPredictor":
        return cls(load_bundle(model_dir), **kwargs)

    def analyze(self, url: str, *, explain: bool = False) -> dict[str, Any]:
        """Аналізує URL.

        Raises:
            InvalidURLError: URL не пройшов перевірку (API перетворює на 422).
        """
        parsed = normalize_url(url, max_length=self.max_url_length)
        # Один і той самий DataFrame іде і в модель, і в SHAP (explain_local нижче).
        X = self.bundle.features_frame(parsed)
        p_raw, p_cal = self.bundle.predict_scores(X)
        p_raw, p_cal = float(p_raw[0]), float(p_cal[0])

        policy: RiskPolicy = self.bundle.policy
        decision = str(policy.decide(p_cal)[0])

        warnings: list[str] = []
        if parsed.scheme_assumed:
            warnings.append("Схему не вказано: припущено http; ознака is_https оцінена як 0.")
        if any(ord(c) > 127 for c in parsed.host):
            warnings.append("Хост містить не-ASCII символи (можливий IDN/омогліф).")
        if policy.t_low is None or policy.t_high is None:
            warnings.append("Політику ризику налаштовано не повністю: частина відповідей недоступна.")

        result: dict[str, Any] = {
            "url_normalized": parsed.normalized,
            "decision": decision,
            "risk_level": policy.risk_level(decision),
            "scores": {
                "phishing": p_cal, "legitimate": 1.0 - p_cal,
                "phishing_uncalibrated": p_raw, "legitimate_uncalibrated": 1.0 - p_raw,
            },
            "thresholds": {"legitimate_max": policy.t_low, "phishing_min": policy.t_high},
            "warnings": warnings,
            "explanation": explain_local(self.bundle, X, self.top_k).to_dict() if explain else None,
            "model": {"run_id": self.bundle.metadata.get("run_id"), "trained_at": self.bundle.metadata.get("trained_at")},
            "disclaimer": DISCLAIMER,
        }
        return result
