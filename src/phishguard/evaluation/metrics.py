"""Метрики якості. Позитивний клас — phishing (is_phishing = 1)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)

from phishguard.risk.policy import LEGIT, PHISH, UNCERTAIN, wilson_upper


def binary_metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    """Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, confusion matrix.

    Матриця: [[TN, FP], [FN, TP]]; рядки — істинний клас (legitimate, phishing).
    ROC-AUC/PR-AUC рахуються за безперервною оцінкою p, решта — за p >= threshold.
    """
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    both = len(np.unique(y)) == 2
    return {
        "n": int(len(y)),
        "threshold": threshold,
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if both else None,
        "pr_auc": float(average_precision_score(y, p)) if both else None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else None,
        "false_negative_rate": float(fn / (fn + tp)) if (fn + tp) else None,
    }


def calibration_metrics(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    """Brier, log-loss, ECE та дані reliability-діаграми (рівні за кількістю біни)."""
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    order = np.argsort(p)
    bins = np.array_split(order, n_bins)
    rows, ece = [], 0.0
    for idx in bins:
        if len(idx) == 0:
            continue
        conf, freq = float(p[idx].mean()), float(y[idx].mean())
        ece += len(idx) / len(y) * abs(conf - freq)
        rows.append({"mean_score": conf, "observed_phishing_rate": freq, "n": int(len(idx))})
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "ece": float(ece),
        "reliability_bins": rows,
    }


def policy_metrics(y: np.ndarray, decisions: np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    """Якість трирівневого рішення: покриття, помилки в зонах, матриця 2x3.

    Матриця: рядки — істинний клас (legitimate, phishing); колонки — відповідь
    (legitimate, phishing, uncertain).
    """
    y = np.asarray(y, dtype=int)
    d = np.asarray(decisions, dtype=object)
    cols = (LEGIT, PHISH, UNCERTAIN)
    matrix = [[int(((y == t) & (d == c)).sum()) for c in cols] for t in (0, 1)]
    n = len(y)

    def zone(mask: np.ndarray, wrong_class: int) -> dict[str, Any]:
        cnt = int(mask.sum())
        err = int(((y == wrong_class) & mask).sum())
        return {
            "n": cnt, "errors": err,
            "error_rate": (err / cnt) if cnt else None,
            "error_rate_upper_wilson": float(wilson_upper(err, cnt, confidence)) if cnt else None,
        }

    decided = d != UNCERTAIN
    acc = float((((d == PHISH) & (y == 1)) | ((d == LEGIT) & (y == 0)))[decided].mean()) if decided.any() else None
    return {
        "n": int(n),
        "coverage": float(decided.mean()),
        "uncertain_share": float((d == UNCERTAIN).mean()),
        "uncertain_phishing_share_of_uncertain": float(y[d == UNCERTAIN].mean()) if (d == UNCERTAIN).any() else None,
        "accuracy_on_decided": acc,
        "phishing_zone": zone(d == PHISH, wrong_class=0),      # легітимні серед відповідей «phishing»
        "legitimate_zone": zone(d == LEGIT, wrong_class=1),    # фішинг серед відповідей «legitimate»
        "phishing_recall_strict": float(((d == PHISH) & (y == 1)).sum() / max(1, (y == 1).sum())),
        "confusion_matrix_2x3": {"rows": ["legitimate", "phishing"], "cols": list(cols), "values": matrix},
    }
