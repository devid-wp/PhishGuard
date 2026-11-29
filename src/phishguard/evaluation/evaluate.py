"""Оцінювання навченої моделі на вибраній частині розбиття (за замовчуванням test).

    python -m phishguard.evaluation.evaluate --run-id <RUN_ID> [--split test]

Тестову вибірку слід оцінювати ОДИН раз, коли всі рішення (ознаки, гіперпараметри,
пороги) зафіксовано. Повторний підбір під test-метрики робить оцінку недійсною.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from phishguard.bundle import load_bundle
from phishguard.config import load_config
from phishguard.evaluation import plots
from phishguard.evaluation.error_analysis import build_error_frame, error_summary, worst_errors
from phishguard.evaluation.metrics import binary_metrics, calibration_metrics, policy_metrics
from phishguard.training.train import validate_run_id
from phishguard.utils import read_json, setup_logging, write_json

log = logging.getLogger(__name__)


def guard_repeated_test_eval(out_dir: Path, split: str, allow_repeat: bool) -> None:
    """Тест оцінюється один раз: повторний запуск потребує явного --allow-repeat."""
    if split == "test" and (out_dir / "metrics.json").exists() and not allow_repeat:
        raise FileExistsError(
            f"{out_dir} already contains a test evaluation. The test set must be evaluated once; "
            "re-evaluating after changes makes the estimate invalid. Use --allow-repeat only for a "
            "deliberate re-run of the SAME frozen model."
        )


def evaluate_run(config_path: str, run_id: str | None, model_dir: Path | None, split: str,
                 allow_repeat: bool = False) -> Path:
    cfg = load_config(config_path)
    model_dir = model_dir or cfg.paths.models_dir / validate_run_id(run_id or "")
    run_name = model_dir.name
    out_dir = cfg.paths.results_dir / run_name / f"eval_{split}"
    guard_repeated_test_eval(out_dir, split, allow_repeat)
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "evaluate.log")
    if split == "test":
        log.warning("Evaluating on TEST: do this once, after all choices are frozen.")

    bundle = load_bundle(model_dir)
    if not (cfg.paths.processed_dir / "dataset.parquet").exists():
        raise FileNotFoundError("processed dataset not found; run prepare first")
    bundle.check_prepared_meta(read_json(cfg.paths.processed_dir / "prepare_meta.json"))
    # перевірка груп між УСІМА частинами (читаємо лише 2 стовпці)
    grp = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", columns=["group", "split"])
    sets = grp.groupby("split")["group"].agg(set)
    for other in sets.index:
        if other != split and sets[split] & sets[other]:
            raise RuntimeError(f"domain groups shared between {split} and {other}: split is invalid")
    data_path = cfg.paths.processed_dir / "dataset.parquet"
    df = pd.read_parquet(data_path, filters=[("split", "==", split)]).reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"no rows for split {split!r} in {data_path}")
    y = df["is_phishing"].to_numpy()

    p_raw, p_cal = bundle.predict_scores(df)
    decisions = bundle.policy.decide(p_cal)

    report = {
        "run_id": run_name, "split": split, "rows": int(len(df)),
        "positive_class": "phishing",
        "raw_score_binary_metrics_at_0.5": binary_metrics(y, p_raw),
        "calibrated_score_binary_metrics_at_0.5": binary_metrics(y, p_cal),
        "raw_calibration": calibration_metrics(y, p_raw),
        "calibrated_calibration": calibration_metrics(y, p_cal),
        "policy": bundle.policy.to_dict(),
        "policy_metrics": policy_metrics(y, decisions, bundle.policy.confidence),
    }
    write_json(out_dir / "metrics.json", report)

    frame = build_error_frame(df, p_raw, p_cal, decisions)
    keep = ["row_id", "url", "group", "is_phishing", "p_raw", "p_cal", "decision", "error_type"]
    frame[keep].to_csv(out_dir / "predictions.csv", index=False)
    worst_errors(frame).to_csv(out_dir / "worst_errors.csv", index=False)
    error_summary(frame).to_csv(out_dir / "error_summary_by_slice.csv", index=False)

    cm = report["calibrated_score_binary_metrics_at_0.5"]["confusion_matrix"]
    plots.plot_confusion(cm, ["legitimate", "phishing"], ["legitimate", "phishing"], out_dir / "confusion_binary.png", "Матриця (поріг 0.5)")
    c23 = report["policy_metrics"]["confusion_matrix_2x3"]
    plots.plot_confusion(c23["values"], c23["cols"], c23["rows"], out_dir / "confusion_policy.png", "Матриця (з невизначеним)")
    plots.plot_roc_pr(y, p_cal, out_dir / "roc_pr.png")
    plots.plot_reliability(report["calibrated_calibration"]["reliability_bins"], out_dir / "reliability_calibrated.png")
    log.info("Evaluation written to %s", out_dir)
    return out_dir


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id")
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--split", default="test", choices=["val", "calib", "test"])
    parser.add_argument("--allow-repeat", action="store_true", help="дозволити повторну оцінку test")
    args = parser.parse_args(argv)
    if not (args.run_id or args.model_dir):
        parser.error("provide --run-id or --model-dir")
    evaluate_run(args.config, args.run_id, args.model_dir, args.split, args.allow_repeat)


if __name__ == "__main__":
    main()
