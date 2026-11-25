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
    return ModelBundle(
        model=model,
        feature_names=list(meta["feature_names"]),
        cat_features=list(meta["cat_features"]),
        calibrator=Calibrator.from_dict(read_json(d / "calibrator.json")),
        policy=RiskPolicy.from_dict(read_json(d / "risk_policy.json")),
        metadata=meta,
    )
