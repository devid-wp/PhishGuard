"""Графіки оцінювання (matplotlib, без GUI)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def plot_confusion(matrix: list[list[int]], col_labels: list[str], row_labels: list[str], path: Path, title: str) -> None:
    m = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(col_labels)), col_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    ax.set_xlabel("відповідь системи")
    ax.set_ylabel("істинний клас")
    ax.set_title(title)
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, str(v), ha="center", va="center", color="white" if v > m.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_roc_pr(y: np.ndarray, p: np.ndarray, path: Path) -> None:
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].plot(fpr, tpr)
    axes[0].plot([0, 1], [0, 1], "--", color="gray")
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC (phishing = позитивний)")
    axes[1].plot(rec, prec)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_reliability(bins: list[dict[str, Any]], path: Path, title: str = "Калібрування") -> None:
    x = [b["mean_score"] for b in bins]
    y = [b["observed_phishing_rate"] for b in bins]
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.plot(x, y, "o-")
    ax.set(xlabel="середня оцінка моделі", ylabel="частка фішингу", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
