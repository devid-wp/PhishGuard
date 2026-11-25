"""Спільні фікстури. УВАГА: синтетичні дані призначені ЛИШЕ для перевірки коду пайплайна.
Вони не імітують PhiUSIIL і з них не можна робити жодних висновків про якість моделі."""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd
import pytest

from phishguard.config import Config, load_config


def make_synthetic_csv(path: Path, n_domains: int = 220, per_domain: int = 6, seed: int = 0) -> None:
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "omega", "sigma", "nova", "terra", "luna", "sol"]
    rows = []
    for i in range(n_domains):
        phish = i % 2 == 0
        if phish:
            host = f"{rng.choice(words)}-{rng.choice(['secure','login','verify'])}{rng.randint(10, 999)}.{rng.choice(['xyz','top','com'])}"
        else:
            host = f"{rng.choice(words)}{rng.choice(words)}.{rng.choice(['com','org','edu'])}"
        for j in range(per_domain):
            scheme = "https" if (rng.random() < (0.5 if phish else 0.9)) else "http"
            path_part = "/".join(rng.choice(words) for _ in range(rng.randint(2 if phish else 0, 5 if phish else 2)))
            query = f"?id={rng.randint(1, 99999)}&t={rng.randint(1, 9)}" if (phish and rng.random() < 0.6) else ""
            url = f"{scheme}://{'www.' if not phish else ''}{host}/{path_part}{query}"
            rows.append({"FILENAME": f"{i}_{j}.txt", "URL": url, "label": 0 if phish else 1})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture()
def synthetic_cfg(tmp_path: Path) -> Config:
    csv = tmp_path / "raw" / "synthetic.csv"
    csv.parent.mkdir()
    make_synthetic_csv(csv)
    cfg = load_config("configs/default.yaml")
    cfg.paths.raw_csv = csv
    cfg.paths.processed_dir = tmp_path / "processed"
    cfg.paths.models_dir = tmp_path / "models"
    cfg.paths.results_dir = tmp_path / "results"
    cfg.data.n_folds = 10
    cfg.data.fold_counts = {"train": 6, "val": 1, "calib": 1, "test": 2}
    cfg.training.iterations = 40
    cfg.training.early_stopping_rounds = 10
    cfg.training.n_trials = 2
    cfg.training.thread_count = 2
    cfg.risk.max_error_legitimate = 0.2
    cfg.risk.max_error_phishing = 0.2
    cfg.explain.sample_size = 100
    return cfg
