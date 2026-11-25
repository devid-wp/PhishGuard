"""Shortcut-bias аблація: ТІЛЬКИ train (навчання) і val (early stopping + оцінка). test/calib не читаються.

    .venv/bin/python experiments/shortcut_bias.py [--config configs/default.yaml]

Параметри CatBoost = baseline_params з конфігурації (без пошуку гіперпараметрів), seed = training.seed.
Поріг для precision/recall/F1 фіксований заздалегідь: 0.5.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np, pandas as pd
from catboost import Pool
from phishguard.config import load_config
from phishguard.evaluation.metrics import binary_metrics
from phishguard.features.extractor import CATEGORICAL_FEATURES, FEATURE_NAMES, active_feature_names
from phishguard.training.train import _make_model, TARGET
from phishguard.utils import library_versions

SHORT = ["url_num_slashes", "path_length", "host_has_www", "is_https"]
EXPS = {
    "A_all": [],
    "B_no_is_https": ["is_https"],
    "C_no_host_has_www": ["host_has_www"],
    "D_no_slashes_path_length": ["url_num_slashes", "path_length"],
    "E_no_all4": SHORT,
    "F_only_4_diagnostic": [f for f in FEATURE_NAMES if f not in SHORT],  # додатковий діагностичний
}

def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--threads", type=int, default=-1)
    a = ap.parse_args(); cfg = load_config(a.config); cfg.training.thread_count = a.threads
    out = Path(cfg.paths.results_dir) / "shortcut_bias"; out.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", filters=[("split", "in", ["train", "val"])])
    assert set(df.split.unique()) == {"train", "val"}
    tr, va = df[df.split == "train"].reset_index(drop=True), df[df.split == "val"].reset_index(drop=True)
    print("train", len(tr), "val", len(va), flush=True)
    params = dict(cfg.training.baseline_params)
    rows, imps = [], []
    for name, excl in EXPS.items():
        feats = active_feature_names([], excl); cats = [c for c in CATEGORICAL_FEATURES if c in feats]
        mk = lambda d: Pool(d[feats], label=d[TARGET], cat_features=cats)
        m = _make_model(cfg, params); t0 = time.time()
        m.fit(mk(tr), eval_set=mk(va)); dt = time.time() - t0
        p = m.predict_proba(mk(va))[:, 1]
        r = binary_metrics(va[TARGET].to_numpy(), p, 0.5)
        (tn, fp), (fn, tp) = r["confusion_matrix"]
        rows.append(dict(experiment=name, n_features=len(feats), excluded=";".join(excl) if name != "F_only_4_diagnostic" else "all except 4",
            roc_auc=r["roc_auc"], pr_auc=r["pr_auc"], precision=r["precision"], recall=r["recall"], f1=r["f1"],
            accuracy=r["accuracy"], TN=tn, FP=fp, FN=fn, TP=tp, best_iteration=int(m.get_best_iteration()),
            train_seconds=round(dt, 1), seed=cfg.training.seed, params=json.dumps(params), threshold=0.5,
            fitted_features=";".join(m.feature_names_)))
        for f, v in zip(m.feature_names_, m.get_feature_importance(mk(tr))):
            imps.append(dict(experiment=name, feature=f, importance_PVC=float(v)))
        print(name, {k: round(rows[-1][k], 4) for k in ("roc_auc", "pr_auc", "precision", "recall", "f1")}, rows[-1]["train_seconds"], "s", flush=True)
        # зріз: фішинг vs. "типовий легітимний профіль" (https+www+без шляху) — діагностика
        prof = (va.is_https == 1) & (va.host_has_www == 1) & (va.path_length <= 1) & (va.query_length == 0)
        rows[-1]["val_share_legit_profile"] = float(prof.mean())
        rows[-1]["val_phishing_with_legit_profile"] = int(((va[TARGET] == 1) & prof).sum())
        rows[-1]["val_phishing_with_legit_profile_recall"] = float((p[((va[TARGET] == 1) & prof).to_numpy()] >= .5).mean())
        rows[-1]["val_phishing_other_recall"] = float((p[((va[TARGET] == 1) & ~prof).to_numpy()] >= .5).mean())
    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(imps).to_csv(out / "importance.csv", index=False)
    json.dump(dict(config=args_cfg if (args_cfg := None) else str(cfg.model_dump(mode="json")), libs=library_versions(),
                   experiments=EXPS, data_split_used=["train", "val"]), open(out / "run_meta.json", "w"), indent=1, default=str)
if __name__ == "__main__":
    main()
