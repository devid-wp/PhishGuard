"""Аналіз помилок класифікації: які URL помилково віднесено і за яких умов."""

from __future__ import annotations

import numpy as np
import pandas as pd

from phishguard.risk.policy import LEGIT, PHISH, UNCERTAIN


def build_error_frame(df: pd.DataFrame, p_raw: np.ndarray, p_cal: np.ndarray, decisions: np.ndarray) -> pd.DataFrame:
    """Додає оцінки, рішення та тип помилки до рядків вибірки.

    error_type: FP (легітимний -> phishing), FN (фішинг -> legitimate),
    UNCERTAIN_LEGIT / UNCERTAIN_PHISH (істинний клас у зоні невизначеності), OK.
    """
    out = df.copy()
    out["p_raw"] = p_raw
    out["p_cal"] = p_cal
    out["decision"] = decisions
    y = out["is_phishing"].to_numpy()
    d = out["decision"].to_numpy()
    etype = np.full(len(out), "OK", dtype=object)
    etype[(y == 0) & (d == PHISH)] = "FP"
    etype[(y == 1) & (d == LEGIT)] = "FN"
    etype[(y == 0) & (d == UNCERTAIN)] = "UNCERTAIN_LEGIT"
    etype[(y == 1) & (d == UNCERTAIN)] = "UNCERTAIN_PHISH"
    out["error_type"] = etype
    return out


def error_summary(frame: pd.DataFrame, top_tlds: int = 15) -> pd.DataFrame:
    """Частка помилок/невизначених у зрізах: TLD, наявність шляху, https, IP-хост, довжина URL."""
    f = frame.copy()
    f["is_error"] = f["error_type"].isin(["FP", "FN"])
    f["is_uncertain"] = f["decision"] == UNCERTAIN
    f["has_path"] = f["path_depth"] > 0
    try:
        f["url_length_bin"] = pd.qcut(f["url_length"], 5, duplicates="drop").astype(str)
    except ValueError:
        f["url_length_bin"] = "all"
    top = f["tld"].value_counts().head(top_tlds).index
    f["tld_top"] = f["tld"].where(f["tld"].isin(top), "other")

    parts = []
    for col in ("tld_top", "has_path", "is_https", "host_is_ip", "url_length_bin"):
        g = f.groupby(col).agg(
            n=("is_error", "size"), error_rate=("is_error", "mean"),
            uncertain_rate=("is_uncertain", "mean"), phishing_share=("is_phishing", "mean"),
        ).reset_index().rename(columns={col: "value"})
        g.insert(0, "slice", col)
        g["value"] = g["value"].astype(str)
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def worst_errors(frame: pd.DataFrame, n: int = 200) -> pd.DataFrame:
    """Найвпевненіші помилки (FP/FN) — найцікавіші для якісного аналізу і SHAP."""
    err = frame[frame["error_type"].isin(["FP", "FN"])].copy()
    err["confidence_in_wrong_answer"] = np.where(err["error_type"] == "FP", err["p_cal"], 1 - err["p_cal"])
    cols = ["row_id", "url", "group", "is_phishing", "p_raw", "p_cal", "decision", "error_type", "confidence_in_wrong_answer"]
    return err.sort_values("confidence_in_wrong_answer", ascending=False).head(n)[[c for c in cols if c in err.columns]]
