"""Артефакти навченої моделі: модель + калібратор + політика ризику + метадані.

Директорія `models/<run_id>/`:
    model.cbm, metadata.json, calibrator.json, risk_policy.json, config_used.yaml
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool

from phishguard.features.extractor import WWW_FEATURES, features_from_parsed
from phishguard.features.normalize import ParsedURL
from phishguard.risk.calibration import Calibrator
from phishguard.risk.policy import RiskPolicy
from phishguard.utils import read_json, write_json


class BundleError(RuntimeError):
    """Артефакти моделі відсутні або пошкоджені."""


@dataclass
class ModelBundle:
    model: CatBoostClassifier
    feature_names: list[str]
    cat_features: list[str]
    calibrator: Calibrator
    policy: RiskPolicy
    metadata: dict[str, Any]

    @property
    def feature_options(self) -> dict[str, Any]:
        """Опції вилучення ознак, з якими навчено модель. Старі бандли (без запису) = за замовчуванням."""
        return {"strip_www": bool(self.metadata.get("feature_options", {}).get("strip_www", False))}

    def features_frame(self, parsed: ParsedURL) -> pd.DataFrame:
        """Єдина точка побудови вхідного рядка для моделі (API, SHAP, скрипти): ті самі опції,
        що й при підготовці навчальних даних, і саме ті колонки в тому порядку, які очікує модель."""
        feats = features_from_parsed(parsed, **self.feature_options)
        return pd.DataFrame([feats])[self.feature_names]

    def check_prepared_meta(self, prepare_meta: dict[str, Any]) -> None:
        """Підготовлені дані (parquet) мають бути пораховані з тими самими опціями ознак, що й модель."""
        prepared = bool(prepare_meta.get("feature_options", {}).get("strip_www", False))
        if prepared != self.feature_options["strip_www"]:
            raise BundleError(
                f"prepared data strip_www={prepared}, model strip_www={self.feature_options['strip_www']}: "
                "features would not match the model. Re-run prepare with the model's config."
            )

    def make_pool(self, X: pd.DataFrame) -> Pool:
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing}")
        return Pool(X[self.feature_names], cat_features=self.cat_features)

    def predict_scores(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """(сира оцінка phishing, калібрована оцінка phishing). Клас 1 = phishing."""
        classes = list(self.model.classes_)
        if classes != [0, 1]:
            raise BundleError(f"unexpected model classes {classes}; expected [0, 1] with 1 = phishing")
        p_raw = self.model.predict_proba(self.make_pool(X))[:, 1]
        return p_raw, self.calibrator.predict(p_raw)

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(directory / "model.cbm"))
        write_json(directory / "metadata.json", {
            **self.metadata, "feature_names": self.feature_names, "cat_features": self.cat_features,
        })
        write_json(directory / "calibrator.json", self.calibrator.to_dict())
        write_json(directory / "risk_policy.json", self.policy.to_dict())


def validate_model_metadata(model: CatBoostClassifier, meta: dict[str, Any]) -> None:
    """metadata.json має точно описувати модель: імена/порядок ознак і категоріальні ознаки.
    Інакше Pool з колонками з metadata подав би моделі ознаки не на свої місця."""
    names, cats = list(meta["feature_names"]), list(meta["cat_features"])
    if list(model.feature_names_) != names:
        raise BundleError(f"metadata feature_names differ from the model's: {list(model.feature_names_)} vs {names}")
    model_cats = [model.feature_names_[i] for i in model.get_cat_feature_indices()]
    if model_cats != cats:
        raise BundleError(f"metadata cat_features {cats} differ from the model's {model_cats}")
    if meta.get("feature_options", {}).get("strip_www") and any(f in names for f in WWW_FEATURES):
        raise BundleError(f"model uses {WWW_FEATURES} although strip_www=true makes them constant")


def load_bundle(directory: str | Path) -> ModelBundle:
    """Завантажує артефакти; кидає BundleError з поясненням, якщо чогось бракує."""
    d = Path(directory)
    needed = ["model.cbm", "metadata.json", "calibrator.json", "risk_policy.json"]
    missing = [n for n in needed if not (d / n).exists()]
    if missing:
        raise BundleError(f"model directory {d} is incomplete, missing: {missing}")
    meta = read_json(d / "metadata.json")
    model = CatBoostClassifier()
    model.load_model(str(d / "model.cbm"))
    validate_model_metadata(model, meta)
    return ModelBundle(
        model=model,
        feature_names=list(meta["feature_names"]),
        cat_features=list(meta["cat_features"]),
        calibrator=Calibrator.from_dict(read_json(d / "calibrator.json")),
        policy=RiskPolicy.from_dict(read_json(d / "risk_policy.json")),
        metadata=meta,
    )
