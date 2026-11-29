"""Навчання CatBoost (основна й єдина модель PhishGuard).

    python -m phishguard.training.train --config configs/default.yaml [--run-id NAME]

Дисципліна даних:
  * тестові рядки НЕ завантажуються взагалі (фільтр при читанні parquet);
  * train -> навчання; val -> early stopping і вибір гіперпараметрів;
  * calib -> калібрування і пороги невизначеності (окрема вибірка);
  * val додатково показує, як калібрування/політика працюють поза calib.
Фінальна оцінка на test виконується окремою командою `phishguard.evaluation.evaluate`.
"""

from __future__ import annotations

import argparse
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from phishguard.bundle import ModelBundle
from phishguard.config import Config, SearchParam, load_config
from phishguard.evaluation.metrics import binary_metrics, calibration_metrics, policy_metrics
from phishguard.features.extractor import CATEGORICAL_FEATURES, FEATURE_NAMES, active_feature_names
from phishguard.risk.calibration import select_and_fit
from phishguard.risk.policy import fit_policy, sensitivity_table
from phishguard.utils import library_versions, read_json, setup_logging, utc_now_iso, write_json

log = logging.getLogger(__name__)

TARGET = "is_phishing"


_RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def validate_run_id(run_id: str) -> str:
    """RUN_ID стає назвою директорії: дозволені лише безпечні символи (без `/`, `..`)."""
    if not _RUN_ID_RE.match(run_id) or ".." in run_id:
        raise ValueError(f"invalid RUN_ID {run_id!r}: use letters, digits, '.', '_', '-' (max 64)")
    return run_id


def check_prepared_data_is_current(cfg: Config, columns: list[str]) -> dict[str, Any]:
    """Захист від застарілих підготовлених даних: розбиття й ознаки мають відповідати
    поточній конфігурації та коду екстрактора. Повертає prepare_meta."""
    meta_path = cfg.paths.processed_dir / "prepare_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run: python -m phishguard.data.prepare")
    meta = read_json(meta_path)
    problems = []
    if meta.get("seed") != cfg.data.seed:
        problems.append(f"data.seed: prepared={meta.get('seed')} config={cfg.data.seed}")
    if meta.get("n_folds") != cfg.data.n_folds or meta.get("fold_counts") != cfg.data.fold_counts:
        problems.append("data.n_folds/fold_counts differ from the values used in prepare")
    prepared_strip = bool(meta.get("feature_options", {}).get("strip_www", False))
    if prepared_strip != cfg.features.strip_www:
        problems.append(f"features.strip_www: prepared={prepared_strip} config={cfg.features.strip_www}")
    if meta.get("features") != list(FEATURE_NAMES):
        problems.append("feature set/order in prepared data differs from the current extractor code")
    missing = [f for f in FEATURE_NAMES if f not in columns]
    if missing:
        problems.append(f"feature columns missing in parquet: {missing}")
    if problems:
        raise RuntimeError("Prepared data is stale: " + "; ".join(problems) + ". Re-run: python -m phishguard.data.prepare")
    return meta


def assert_groups_disjoint(df: pd.DataFrame) -> None:
    """Повторна перевірка: жоден домен-група не зустрічається у двох частинах."""
    sets = df.groupby("split")["group"].agg(set)
    names = list(sets.index)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = sets[a] & sets[b]
            if common:
                raise RuntimeError(f"domain groups shared between {a} and {b}: {sorted(common)[:5]}")


def check_gpu(cfg: Config) -> None:
    """Для task_type=GPU: швидко й зрозуміло падає, якщо CatBoost не бачить GPU."""
    if cfg.training.task_type != "GPU":
        return
    from catboost.utils import get_gpu_device_count

    n = get_gpu_device_count()
    if n < 1:
        raise RuntimeError(
            "task_type=GPU, but CatBoost sees 0 CUDA devices. Check `nvidia-smi` (driver) and that the "
            "installed catboost wheel supports GPU; or switch training.task_type to CPU."
        )
    log.info("CatBoost sees %d GPU device(s); using devices=%s", n, cfg.training.devices)


@dataclass
class TrainingInputs:
    frames: dict[str, pd.DataFrame]
    feature_names: list[str]
    cat_features: list[str]
    prepare_meta: dict[str, Any]


def prepare_training_inputs(cfg: Config) -> TrainingInputs:
    """Читає train/val/calib (рядки test не завантажуються) і виконує всі перевірки до навчання."""
    path = cfg.paths.processed_dir / "dataset.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m phishguard.data.prepare")
    df = pd.read_parquet(path, filters=[("split", "!=", "test")])
    if (df["split"] == "test").any():
        raise RuntimeError("test rows leaked into training frame")  # самоперевірка
    meta = check_prepared_data_is_current(cfg, list(df.columns))
    assert_groups_disjoint(df)
    frames = {name: part.reset_index(drop=True) for name, part in df.groupby("split")}
    for need in ("train", "val", "calib"):
        if need not in frames or frames[need][TARGET].nunique() < 2:
            raise RuntimeError(f"split {need!r} is missing or has a single class")
    shares = {k: round(float(v[TARGET].mean()), 4) for k, v in frames.items()}
    if max(shares.values()) - min(shares.values()) > 0.05:
        log.warning("Phishing share differs noticeably between splits: %s", shares)
    feature_names = active_feature_names(cfg.features.exclude_groups, cfg.features.exclude_features)
    if any(f.startswith("ref__") for f in feature_names):
        raise RuntimeError("reference (disputed) columns must never be model features")
    cat_features = [f for f in CATEGORICAL_FEATURES if f in feature_names]
    return TrainingInputs(frames, feature_names, cat_features, meta)


def load_training_frames(cfg: Config) -> dict[str, pd.DataFrame]:
    """Лише train/val/calib (test не читається)."""
    return prepare_training_inputs(cfg).frames


def sample_params(rng: np.random.RandomState, space: dict[str, SearchParam]) -> dict[str, float]:
    """Один випадковий кандидат із простору пошуку (відтворюваний через rng)."""
    out: dict[str, float] = {}
    for name, sp in space.items():
        if sp.type == "int":
            out[name] = int(rng.randint(int(sp.low), int(sp.high) + 1))
        elif sp.type == "float":
            out[name] = float(rng.uniform(sp.low, sp.high))
        else:  # loguniform
            out[name] = float(np.exp(rng.uniform(np.log(sp.low), np.log(sp.high))))
    return out


def _make_model(cfg: Config, params: dict[str, float]) -> CatBoostClassifier:
    t = cfg.training
    kwargs: dict[str, Any] = dict(
        loss_function="Logloss", eval_metric="Logloss", iterations=t.iterations,
        early_stopping_rounds=t.early_stopping_rounds, random_seed=t.seed,
        task_type=t.task_type, allow_writing_files=False, verbose=0, use_best_model=True,
        bootstrap_type="Bayesian",  # явно: bagging_temperature чинний лише для Bayesian (CPU і GPU)
    )
    if t.task_type == "GPU":
        kwargs["devices"] = t.devices
    else:
        kwargs["thread_count"] = t.thread_count
    if t.auto_class_weights:
        kwargs["auto_class_weights"] = t.auto_class_weights
    p = dict(params)
    if "depth" in p:
        p["depth"] = int(p["depth"])
    kwargs.update(p)
    return CatBoostClassifier(**kwargs)


def _score(selection_metric: str, y: np.ndarray, p: np.ndarray) -> float:
    """Менше = краще (pr_auc інвертується)."""
    if selection_metric == "logloss":
        return float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))
    return -float(average_precision_score(y, p))


def run_training(cfg: Config, run_id: str | None = None, check_only: bool = False) -> Path | None:
    """Повне навчання. При check_only=True виконує всі перевірки й будує Pool/модель, але НЕ навчає."""
    t = cfg.training
    run_id = validate_run_id(run_id or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}_seed{t.seed}")
    model_dir = cfg.paths.models_dir / run_id
    result_dir = cfg.paths.results_dir / run_id
    if not check_only:
        if model_dir.exists() or result_dir.exists():
            raise FileExistsError(
                f"RUN_ID {run_id!r} already used ({model_dir} or {result_dir} exists). "
                "Choose a new --run-id (existing runs are never overwritten)."
            )
        setup_logging(result_dir / "train.log")
    else:
        setup_logging(None)
    log.info("Run %s | task_type=%s | seed=%d%s", run_id, t.task_type, t.seed, " | CHECK ONLY" if check_only else "")
    check_gpu(cfg)

    inputs = prepare_training_inputs(cfg)
    frames, feature_names, cat_features = inputs.frames, inputs.feature_names, inputs.cat_features
    log.info("Features: %d (categorical: %s); excluded groups: %s",
             len(feature_names), cat_features, cfg.features.exclude_groups)
    log.info("Rows: %s", {k: len(v) for k, v in frames.items()})

    def pool(name: str) -> Pool:
        return Pool(frames[name][feature_names], label=frames[name][TARGET], cat_features=cat_features)

    train_pool, val_pool = pool("train"), pool("val")
    if check_only:
        _make_model(cfg, dict(t.baseline_params))  # перевірка конструювання моделі
        log.info("CHECK OK: data, splits, features, pools and model config are valid. Nothing was trained or saved.")
        return None
    y_val = frames["val"][TARGET].to_numpy()

    # --- пошук гіперпараметрів (trial 0 = baseline); відбір лише за val ---
    rng = np.random.RandomState(t.seed)
    candidates = [("baseline", dict(t.baseline_params))]
    for i in range(1, t.n_trials):
        candidates.append((f"random_{i}", sample_params(rng, t.search_space)))

    trials: list[dict[str, Any]] = []
    best: tuple[float, CatBoostClassifier, dict[str, float], str] | None = None
    for name, params in candidates:
        model = _make_model(cfg, params)
        model.fit(train_pool, eval_set=val_pool)
        p_val = model.predict_proba(val_pool)[:, 1]
        score = _score(t.selection_metric, y_val, p_val)
        row = {
            "trial": name, **params, "best_iteration": int(model.get_best_iteration()),
            "val_logloss": float(log_loss(y_val, np.clip(p_val, 1e-7, 1 - 1e-7), labels=[0, 1])),
            "val_pr_auc": float(average_precision_score(y_val, p_val)),
            "val_roc_auc": float(roc_auc_score(y_val, p_val)),
            "selection_score": score,
        }
        trials.append(row)
        log.info("trial %-10s %s", name, {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items() if k != "trial"})
        if best is None or score < best[0]:
            best = (score, model, params, name)
    assert best is not None
    _, model, best_params, best_name = best
    log.info("Best trial: %s %s", best_name, best_params)
    pd.DataFrame(trials).to_csv(result_dir / "trials.csv", index=False)

    # --- калібрування та пороги на окремій calib-вибірці ---
    calib_pool = pool("calib")
    p_calib_raw = model.predict_proba(calib_pool)[:, 1]
    y_calib = frames["calib"][TARGET].to_numpy()
    calibrator, cv_scores = select_and_fit(p_calib_raw, y_calib, cfg.calibration.method, cfg.calibration.cv_folds, t.seed)
    p_calib = calibrator.predict(p_calib_raw)
    policy = fit_policy(
        p_calib, y_calib, max_error_legitimate=cfg.risk.max_error_legitimate,
        max_error_phishing=cfg.risk.max_error_phishing, confidence=cfg.risk.confidence,
    )
    sens = sensitivity_table(p_calib, y_calib, cfg.risk.sensitivity_targets, cfg.risk.confidence)
    sens.to_csv(result_dir / "risk_sensitivity_calib.csv", index=False)
    log.info("Calibrator: %s (cv brier: %s); policy: t_low=%s t_high=%s", calibrator.method, cv_scores, policy.t_low, policy.t_high)
    if policy.t_high is None or policy.t_low is None:
        log.warning("A decision zone is unavailable at the chosen error targets; see risk_sensitivity_calib.csv")

    # --- діагностика на val (НЕ test) ---
    p_val_raw = model.predict_proba(val_pool)[:, 1]
    p_val_cal = calibrator.predict(p_val_raw)
    val_report = {
        "raw_binary_metrics": binary_metrics(y_val, p_val_raw),
        "calibrated_binary_metrics": binary_metrics(y_val, p_val_cal),
        "raw_calibration": calibration_metrics(y_val, p_val_raw),
        "calibrated_calibration": calibration_metrics(y_val, p_val_cal),
        "policy_metrics": policy_metrics(y_val, policy.decide(p_val_cal), cfg.risk.confidence),
        "note": "val використано для early stopping і вибору гіперпараметрів: оцінки оптимістичні; фінальні — на test.",
    }

    bundle = ModelBundle(
        model=model, feature_names=feature_names, cat_features=cat_features,
        calibrator=calibrator, policy=policy,
        metadata={
            "run_id": run_id, "trained_at": utc_now_iso(), "best_trial": best_name,
            "best_params": best_params, "best_iteration": int(model.get_best_iteration()),
            "seed": t.seed, "task_type": t.task_type, "libraries": library_versions(),
            "positive_class": "phishing (is_phishing=1; dataset label 0)",
            "dataset": inputs.prepare_meta,
            "excluded_groups": cfg.features.exclude_groups,
            "excluded_features": cfg.features.exclude_features,
            "feature_options": {"strip_www": cfg.features.strip_www},
        },
    )
    bundle.save(model_dir)
    with open(model_dir / "config_used.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg.model_dump(mode="json"), fh, allow_unicode=True, sort_keys=False)
    write_json(result_dir / "train_summary.json", {
        "run_id": run_id, "best_trial": best_name, "best_params": best_params,
        "calibration_cv_brier": cv_scores, "calibrator": calibrator.method,
        "policy": policy.to_dict(), "validation_report": val_report,
    })
    log.info("Saved model to %s. Test set was NOT used. Next: python -m phishguard.evaluation.evaluate --run-id %s", model_dir, run_id)
    return model_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--check", action="store_true",
                        help="лише перевірки (дані, розбиття, GPU, конфіг); без навчання і без запису артефактів")
    args = parser.parse_args(argv)
    try:
        run_training(load_config(args.config), args.run_id, check_only=args.check)
    except (FileNotFoundError, FileExistsError, RuntimeError, ValueError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
