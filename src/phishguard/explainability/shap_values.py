"""SHAP-пояснення для CatBoost (TreeSHAP, реалізація CatBoost `ShapValues`).

Що це означає (і чого не означає):
  * значення SHAP — адитивний внесок ознаки у вихід МОДЕЛІ (log-odds класу phishing, до
    калібрування) для конкретного прикладу відносно базового значення;
  * додатний внесок штовхає оцінку моделі до phishing, від'ємний — до legitimate;
  * це пояснення поведінки моделі, а НЕ причинно-наслідковий зв'язок у реальному світі;
    за корельованих ознак внесок розподіляється між ними не однозначно.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from catboost import Pool

from phishguard.bundle import ModelBundle

EXPLANATION_NOTE = (
    "Внески SHAP описують, як ознаки змінили оцінку моделі (log-odds, до калібрування) "
    "відносно середнього; це не причинно-наслідкові зв'язки."
)


@dataclass(frozen=True)
class Contribution:
    feature: str
    value: float | int | str
    shap: float
    direction: str  # toward_phishing | toward_legitimate


@dataclass(frozen=True)
class LocalExplanation:
    base_value: float           # очікуваний log-odds (середнє за навчальними даними)
    raw_log_odds: float         # base_value + sum(shap)
    contributions: list[Contribution]  # відсортовано за |shap| спадно (top_k)
    other_features_shap: float  # сума внесків ознак, що не потрапили в top_k
    note: str = EXPLANATION_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_shap(bundle: ModelBundle, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """Повертає (матриця SHAP n x f, базове значення). Перевірка адитивності — у тестах."""
    pool: Pool = bundle.make_pool(X)
    sv = bundle.model.get_feature_importance(pool, type="ShapValues")
    return sv[:, :-1], float(sv[0, -1])


def explain_local(bundle: ModelBundle, row: pd.DataFrame, top_k: int = 8) -> LocalExplanation:
    """Пояснення одного прогнозу: top-k внесків за модулем."""
    if len(row) != 1:
        raise ValueError("explain_local expects a single-row DataFrame")
    values, base = compute_shap(bundle, row)
    shap_row = values[0]
    order = np.argsort(-np.abs(shap_row))
    top = order[:top_k]
    contribs = []
    for i in top:
        name = bundle.feature_names[i]
        raw_val = row.iloc[0][name]
        val: float | int | str = raw_val if isinstance(raw_val, str) else float(raw_val)
        contribs.append(Contribution(name, val, float(shap_row[i]),
                                     "toward_phishing" if shap_row[i] > 0 else "toward_legitimate"))
    rest = float(shap_row[order[top_k:]].sum()) if len(order) > top_k else 0.0
    return LocalExplanation(base, base + float(shap_row.sum()), contribs, rest)


def global_importance(values: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    """Середнє |SHAP| по вибірці (глобальна важливість ознак для МОДЕЛІ)."""
    imp = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "mean_shap_signed": values.mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    imp["rank"] = np.arange(1, len(imp) + 1)
    return imp
