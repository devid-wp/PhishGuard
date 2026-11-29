"""Абляція ознаки `host_has_www` (shortcut у PhiUSIIL). ТІЛЬКИ train і val; calib/test не читаються.

    nice -n 19 .venv/bin/python -I experiments/www_ablation.py --threads 4

Дисципліна:
  * навчання — train; early stopping — груповий holdout 10 % ДОМЕНІВ усередині train
    (щоб val не впливав на модель і лишався чистим для порівняння);
  * порівняння — val; поріг 0.5 зафіксовано заздалегідь; гіперпараметри однакові для всіх
    варіантів = best_params продакшн-моделі (без нового пошуку);
  * test не використовується взагалі.

Варіанти:
  baseline       — усі 53 ознаки, як у продакшн-моделі;
  no_www_feature — без колонки host_has_www (решта ознак як є, тобто 'www.' лишається в
                   host_length, url_length, url_num_dots, ентропіях...);
  www_invariant  — ознаки пораховано з strip_www=True (префікс 'www.' прибрано до вилучення
                   всіх ознак) і без host_has_www; запропонована зміна пайплайна.

Додатково:
  * www-flip на val: для кожного val-URL будується пара з/без 'www.'; рахується частка
    змінених рішень і середній |Δp| (саме цей дефект побачено на https://shool vs https://www.shool);
  * перевірка на відомих легітимних URL (вручну складений список, не з датасету).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import Pool
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupShuffleSplit

from phishguard.config import load_config
from phishguard.evaluation.metrics import binary_metrics
from phishguard.features.extractor import CATEGORICAL_FEATURES, FEATURE_NAMES, active_feature_names, extract_features
from phishguard.training.train import TARGET, _make_model
from phishguard.utils import library_versions, read_json

THRESHOLD = 0.5

# Відомі легітимні адреси (складено вручну, не з PhiUSIIL). Половина — без 'www.', з шляхами/query,
# тобто ті форми, яких у легітимному класі набору немає зовсім.
KNOWN_LEGIT = [
    "https://www.google.com", "https://google.com", "https://www.google.com/search?q=catboost",
    "https://github.com", "https://github.com/catboost/catboost", "https://www.github.com",
    "https://en.wikipedia.org/wiki/Phishing", "https://wikipedia.org", "https://www.wikipedia.org",
    "https://docs.python.org/3/library/urllib.parse.html", "https://www.python.org", "https://python.org",
    "https://stackoverflow.com/questions", "https://www.bbc.co.uk/news", "https://bbc.co.uk",
    "https://mail.google.com/mail/u/0/", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://youtube.com",
    "https://www.amazon.com", "https://amazon.com/gp/cart/view.html", "https://www.microsoft.com/en-us",
    "https://microsoft.com", "https://login.microsoftonline.com", "https://www.apple.com", "https://apple.com",
    "https://www.paypal.com", "https://paypal.com", "https://www.mozilla.org/en-US/firefox/",
    "https://developer.mozilla.org/en-US/docs/Web", "https://pypi.org/project/catboost/", "https://news.ycombinator.com",
    "https://www.reddit.com/r/python/", "https://reddit.com", "https://www.linkedin.com", "https://linkedin.com/in/test",
    "https://diia.gov.ua", "https://www.kpi.ua", "https://kpi.ua", "https://www.ukr.net", "https://ukr.net",
    "http://example.com", "https://www.example.com", "https://archive.org/web/", "https://www.nytimes.com",
    "https://nytimes.com", "https://cloud.google.com/docs", "https://www.cloudflare.com", "https://cloudflare.com",
    "https://shool", "https://www.shool",
]


def toggle_www(url: str) -> str:
    scheme, rest = url.split("://", 1)
    return f"{scheme}://{rest[4:]}" if rest.lower().startswith("www.") else f"{scheme}://www.{rest}"


def featurize(urls: pd.Series, strip_www: bool) -> pd.DataFrame:
    return pd.DataFrame.from_records([extract_features(u, strip_www=strip_www) for u in urls])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--model-dir", default="models/phishguard_gpu_03", help="звідки взяти best_params")
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    cfg = load_config(a.config)
    cfg.training.task_type = "CPU"
    cfg.training.thread_count = a.threads
    params = read_json(Path(a.model_dir) / "metadata.json")["best_params"]
    out = Path(cfg.paths.results_dir) / "www_ablation"
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", filters=[("split", "in", ["train", "val"])])
    assert set(df.split.unique()) == {"train", "val"}, "only train/val may be loaded"
    tr = df[df.split == "train"].reset_index(drop=True)
    va = df[df.split == "val"].reset_index(drop=True)
    fit_idx, es_idx = next(GroupShuffleSplit(1, test_size=0.1, random_state=cfg.training.seed).split(tr, groups=tr["group"]))
    print(f"train_fit={len(fit_idx)} train_es={len(es_idx)} val={len(va)}", flush=True)

    # Варіант www_invariant потребує перерахунку ознак (з тих самих сирих URL).
    t0 = time.time()
    tr_inv, va_inv = featurize(tr["url"], True), featurize(va["url"], True)
    va_flip_urls = va["url"].map(toggle_www)
    va_flip, va_flip_inv = featurize(va_flip_urls, False), featurize(va_flip_urls, True)
    known = pd.Series(KNOWN_LEGIT)
    kn, kn_inv = featurize(known, False), featurize(known, True)
    print(f"featurized in {time.time() - t0:.0f}s", flush=True)
    for col in ("url", TARGET, "group"):
        tr_inv[col], va_inv[col] = tr[col], va[col]

    variants = {
        "baseline": (tr, va, va_flip, kn, []),
        "no_www_feature": (tr, va, va_flip, kn, ["host_has_www"]),
        "www_invariant": (tr_inv, va_inv, va_flip_inv, kn_inv, ["host_has_www"]),
    }
    y_val = va[TARGET].to_numpy()
    rows, known_rows, imps = [], [], []
    for name, (TR, VA, VF, KN, excl) in variants.items():
        feats = active_feature_names([], excl)
        cats = [c for c in CATEGORICAL_FEATURES if c in feats]
        pool = lambda d, lab=True: Pool(d[feats], label=d[TARGET] if lab else None, cat_features=cats)  # noqa: E731
        m = _make_model(cfg, params)
        t0 = time.time()
        m.fit(pool(TR.iloc[fit_idx]), eval_set=pool(TR.iloc[es_idx]))
        dt = time.time() - t0
        assert list(m.feature_names_) == feats
        p = m.predict_proba(pool(VA))[:, 1]
        pf = m.predict_proba(pool(VF, False))[:, 1]
        pk = m.predict_proba(pool(KN, False))[:, 1]
        r = binary_metrics(y_val, p, THRESHOLD)
        (tn, fp), (fn, tp) = r["confusion_matrix"]
        flip = (p >= THRESHOLD) != (pf >= THRESHOLD)
        dp = np.abs(p - pf)
        row = dict(
            variant=name, n_features=len(feats), excluded=";".join(excl), strip_www=name == "www_invariant",
            roc_auc=r["roc_auc"], pr_auc=r["pr_auc"], precision=r["precision"], recall=r["recall"], f1=r["f1"],
            fpr=r["false_positive_rate"], fnr=r["false_negative_rate"],
            brier=float(brier_score_loss(y_val, p)), logloss=float(log_loss(y_val, np.clip(p, 1e-7, 1 - 1e-7))),
            TN=tn, FP=fp, FN=fn, TP=tp,
            www_flip_decision_rate=float(flip.mean()),
            www_flip_decision_rate_legit=float(flip[y_val == 0].mean()),
            www_flip_decision_rate_phish=float(flip[y_val == 1].mean()),
            www_flip_mean_abs_dp=float(dp.mean()),
            known_legit_n=len(pk), known_legit_fp=int((pk >= THRESHOLD).sum()),
            known_legit_fpr=float((pk >= THRESHOLD).mean()),
            known_legit_mean_p=float(pk.mean()),
            best_iteration=int(m.get_best_iteration()), train_seconds=round(dt, 1),
            seed=cfg.training.seed, params=json.dumps(params), threshold=THRESHOLD,
        )
        rows.append(row)
        for u, pv in zip(KNOWN_LEGIT, pk):
            known_rows.append(dict(variant=name, url=u, p_phishing_raw=float(pv), decision_at_05=int(pv >= THRESHOLD)))
        for f, v in zip(m.feature_names_, m.get_feature_importance(pool(TR.iloc[fit_idx]))):
            imps.append(dict(variant=name, feature=f, importance_PVC=float(v)))
        print(name, {k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()
                     if k not in ("params", "excluded")}, flush=True)

    pd.DataFrame(rows).to_csv(out / "results.csv", index=False)
    pd.DataFrame(known_rows).to_csv(out / "known_legit.csv", index=False)
    pd.DataFrame(imps).to_csv(out / "importance.csv", index=False)
    with open(out / "run_meta.json", "w", encoding="utf-8") as fh:
        json.dump(dict(params=params, params_source=a.model_dir, threads=a.threads, libs=library_versions(),
                       splits_used=["train", "val"], early_stopping="10% domain-group holdout of train",
                       threshold=THRESHOLD, features_all=list(FEATURE_NAMES)), fh, indent=1)


if __name__ == "__main__":
    main()
