"""Типізована конфігурація (YAML -> pydantic) з підтримкою `extends`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")  # помилки в назвах ключів не мовчки ігноруються


class PathsConfig(_Strict):
    raw_csv: Path = Path("data/raw/PhiUSIIL_Phishing_URL_Dataset.csv")
    processed_dir: Path = Path("data/processed")
    models_dir: Path = Path("models")
    results_dir: Path = Path("results")


class FeaturesConfig(_Strict):
    max_url_length: int = 2048
    # Прибирати ведущий 'www.' перед вилученням усіх ознак (www-інваріантність). У PhiUSIIL
    # 100 % легітимних URL мають 'www.' -> без цього модель вчить ярлик; див. docs/www_shortcut_analysis.md.
    strip_www: bool = False
    exclude_groups: list[str] = []
    exclude_features: list[str] = []

    @model_validator(mode="after")
    def _check_www(self) -> "FeaturesConfig":
        if self.strip_www and "host_has_www" not in self.exclude_features:
            raise ValueError("features.strip_www=true makes host_has_www constant: add it to exclude_features")
        return self


class DataConfig(_Strict):
    seed: int = 42
    n_folds: int = 20
    fold_counts: dict[str, int] = {"train": 14, "val": 2, "calib": 2, "test": 2}
    leakage_auc_threshold: float = 0.98

    @model_validator(mode="after")
    def _check_folds(self) -> "DataConfig":
        if set(self.fold_counts) != {"train", "val", "calib", "test"}:
            raise ValueError("fold_counts must have keys train, val, calib, test")
        if any(v < 1 for v in self.fold_counts.values()):
            raise ValueError("every split needs at least one fold")
        if sum(self.fold_counts.values()) != self.n_folds:
            raise ValueError("sum(fold_counts) must equal n_folds")
        return self


class SearchParam(_Strict):
    type: Literal["int", "float", "loguniform"]
    low: float
    high: float


class TrainingConfig(_Strict):
    seed: int = 42
    task_type: Literal["CPU", "GPU"] = "CPU"
    devices: str = "0"
    thread_count: int = -1
    iterations: int = 3000
    early_stopping_rounds: int = 100
    selection_metric: Literal["logloss", "pr_auc"] = "logloss"
    n_trials: int = 20
    auto_class_weights: Literal["Balanced", "SqrtBalanced"] | None = None
    baseline_params: dict[str, float] = {
        "depth": 6, "learning_rate": 0.1, "l2_leaf_reg": 3.0, "bagging_temperature": 1.0,
    }
    search_space: dict[str, SearchParam] = {}


class CalibrationConfig(_Strict):
    method: Literal["sigmoid", "isotonic", "auto"] = "auto"
    cv_folds: int = 5


class RiskConfig(_Strict):
    max_error_legitimate: float = 0.01
    max_error_phishing: float = 0.01
    confidence: float = 0.95
    sensitivity_targets: list[float] = [0.001, 0.005, 0.01, 0.02, 0.05]


class ExplainConfig(_Strict):
    sample_size: int = 5000
    top_k: int = 8


class ApiConfig(_Strict):
    log_urls: bool = False
    top_k: int = 8


class Config(_Strict):
    paths: PathsConfig = PathsConfig()
    features: FeaturesConfig = FeaturesConfig()
    data: DataConfig = DataConfig()
    training: TrainingConfig = TrainingConfig()
    calibration: CalibrationConfig = CalibrationConfig()
    risk: RiskConfig = RiskConfig()
    explain: ExplainConfig = ExplainConfig()
    api: ApiConfig = ApiConfig()


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_raw(path: Path, _depth: int = 0) -> dict[str, Any]:
    if _depth > 5:
        raise ValueError("config `extends` nesting is too deep")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"config {path} must be a mapping")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    parent_path = Path(parent)
    for candidate in (parent_path, path.parent / parent_path, path.parent / parent_path.name):
        if candidate.exists():
            parent_path = candidate
            break
    else:
        raise FileNotFoundError(f"extends target not found: {parent}")
    return _deep_merge(_load_raw(parent_path, _depth + 1), data)


def load_config(path: str | Path = "configs/default.yaml") -> Config:
    """Завантажує конфігурацію (з `extends`) і перевіряє її схему."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    return Config.model_validate(_load_raw(path))
