import numpy as np

from phishguard.evaluation.metrics import binary_metrics, calibration_metrics, policy_metrics


def test_binary_metrics_known_case():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.4, 0.6, 0.1])
    m = binary_metrics(y, p)
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]  # TN FP / FN TP
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5
    assert 0 <= m["roc_auc"] <= 1 and 0 <= m["pr_auc"] <= 1


def test_policy_metrics_counts():
    y = np.array([1, 1, 0, 0, 1, 0])
    d = np.array(["phishing", "uncertain", "legitimate", "phishing", "legitimate", "uncertain"], dtype=object)
    m = policy_metrics(y, d)
    assert m["confusion_matrix_2x3"]["values"] == [[1, 1, 1], [1, 1, 1]]
    assert m["phishing_zone"]["n"] == 2 and m["phishing_zone"]["errors"] == 1
    assert m["legitimate_zone"]["n"] == 2 and m["legitimate_zone"]["errors"] == 1
    assert abs(m["coverage"] - 4 / 6) < 1e-9


def test_calibration_metrics_perfect():
    y = np.array([0] * 50 + [1] * 50)
    p = np.where(y == 1, 0.99, 0.01)
    m = calibration_metrics(y, p, n_bins=5)
    assert m["ece"] < 0.02 and m["brier"] < 0.001
