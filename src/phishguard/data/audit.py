"""Аудит набору: баланс, домени, дублікати, розподіли за класами, одноознакова відокремленість.

Усі висновки — описові статистики для рішень автора. Жодна ознака не відкидається
автоматично; позначка `flag_review` означає лише «перевірити вручну».
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def class_balance(df: pd.DataFrame) -> dict[str, Any]:
    """Розміри та частка фішингу по частинах розбиття."""
    out: dict[str, Any] = {}
    for name, part in df.groupby("split"):
        out[str(name)] = {
            "rows": int(len(part)),
            "phishing": int(part["is_phishing"].sum()),
            "phishing_share": float(part["is_phishing"].mean()),
            "groups": int(part["group"].nunique()),
        }
    out["all"] = {
        "rows": int(len(df)),
        "phishing": int(df["is_phishing"].sum()),
        "phishing_share": float(df["is_phishing"].mean()),
        "groups": int(df["group"].nunique()),
    }
    return out


def domain_audit(df: pd.DataFrame, top_n: int = 20) -> dict[str, Any]:
    """Концентрація доменів та домени, що трапляються в обох класах."""
    per = df.groupby("group")["is_phishing"].agg(rows="size", phishing="sum")
    both = per[(per["phishing"] > 0) & (per["phishing"] < per["rows"])]
    top = per.sort_values("rows", ascending=False).head(top_n)
    rows_sorted = per["rows"].sort_values(ascending=False)
    top1pct = max(1, int(len(per) * 0.01))
    return {
        "n_groups": int(len(per)),
        "groups_in_both_classes": int(len(both)),
        "rows_in_groups_with_both_classes": int(both["rows"].sum()),
        "share_rows_in_top1pct_groups": float(rows_sorted.head(top1pct).sum() / rows_sorted.sum()),
        "single_row_groups": int((per["rows"] == 1).sum()),
        "top_groups": [
            {"group": str(g), "rows": int(r.rows), "phishing": int(r.phishing)} for g, r in top.iterrows()
        ],
    }


def distribution_by_class(df: pd.DataFrame) -> dict[str, Any]:
    """Короткі описові порівняння класів для виявлення артефактів збору.

    Викликається лише для train: рішення про ознаки не повинні спиратися на test.
    """
    def share(mask: pd.Series) -> dict[str, float]:
        return {
            "legitimate": float(mask[df["is_phishing"] == 0].mean()),
            "phishing": float(mask[df["is_phishing"] == 1].mean()),
        }

    return {
        "url_length_median": df.groupby("is_phishing")["url_length"].median().rename({0: "legitimate", 1: "phishing"}).to_dict(),
        "share_with_path": share(df["path_depth"] > 0),
        "share_empty_path": share(df["path_length"] == 0),
        "share_root_slash_only": share(df["path_length"] == 1),
        "share_ends_with_slash": share(df["url"].str.endswith("/")),
        "share_with_query": share(df["query_length"] > 0),
        "share_https": share(df["is_https"] == 1),
        "share_ip_host": share(df["host_is_ip"] == 1),
        "share_www": share(df["host_has_www"] == 1),
        "tld_top10_by_class": {
            cls: df.loc[df["is_phishing"] == flag, "tld"].value_counts(normalize=True).head(10).round(4).to_dict()
            for cls, flag in (("legitimate", 0), ("phishing", 1))
        },
    }


def single_feature_auc(train: pd.DataFrame, columns: list[str], threshold: float) -> list[dict[str, Any]]:
    """ROC-AUC кожної числової ознаки окремо (орієнтація не важлива: max(auc, 1-auc)).

    Рахується ЛИШЕ на train. Дуже висока відокремленість однією ознакою — привід перевірити,
    чи ознака не кодує мітку (витік/артефакт), а не доказ витоку.
    """
    y = train["is_phishing"].to_numpy()
    rows: list[dict[str, Any]] = []
    for col in columns:
        x = pd.to_numeric(train[col], errors="coerce")
        valid = x.notna().to_numpy()
        if valid.sum() < 2 or len(np.unique(y[valid])) < 2 or x[valid].nunique() < 2:
            rows.append({"feature": col, "auc": None, "flag_review": False, "note": "constant or insufficient data"})
            continue
        auc = float(roc_auc_score(y[valid], x[valid]))
        sep = max(auc, 1 - auc)
        rows.append({"feature": col, "auc": auc, "separation": sep, "flag_review": bool(sep >= threshold), "note": ""})
    rows.sort(key=lambda r: -(r.get("separation") or 0))
    return rows


def constant_features(train: pd.DataFrame, columns: list[str]) -> list[str]:
    return [c for c in columns if train[c].nunique(dropna=False) <= 1]
