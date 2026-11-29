"""Підготовка даних: завантаження PhiUSIIL, перевірка міток, ознаки з сирого URL,
дедуплікація, групове розбиття, аудит.

    python -m phishguard.data.prepare --config configs/default.yaml

Вихід:
    data/processed/dataset.parquet      — ознаки + службові колонки (git-ignored)
    data/processed/prepare_meta.json    — хеш CSV, розміри, версії
    results/data_audit/audit.json       — звіт аудиту
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

from phishguard.config import Config, load_config
from phishguard.data import audit as audit_mod
from phishguard.data.columns import COLUMN_BY_NAME, DISPUTED_COLUMNS, EXPECTED_N_COLUMNS, LABEL_COLUMN, URL_COLUMN
from phishguard.data.splitting import assign_splits
from phishguard.features.extractor import FEATURE_NAMES, dedup_key, features_from_parsed, group_key
from phishguard.features.normalize import InvalidURLError, normalize_url
from phishguard.utils import library_versions, setup_logging, sha256_file, utc_now_iso, write_json

log = logging.getLogger(__name__)

REF_PREFIX = "ref__"


class DatasetError(RuntimeError):
    """Датасет відсутній або має неочікувану структуру."""


def load_raw(csv_path: Path) -> pd.DataFrame:
    """Читає лише потрібні стовпці (URL, label, довідкові спірні) і перевіряє структуру."""
    if not csv_path.exists():
        raise DatasetError(
            f"Dataset not found: {csv_path}\n"
            "Place the PhiUSIIL CSV there (data/raw/) — see README. The dataset is not stored in Git."
        )
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    if len(header) != EXPECTED_N_COLUMNS:
        log.warning("CSV has %d columns, expected %d", len(header), EXPECTED_N_COLUMNS)
    unknown = [c for c in header if c not in COLUMN_BY_NAME]
    missing = [c for c in COLUMN_BY_NAME if c not in header]
    if unknown:
        log.warning("Unknown columns (not in registry): %s", unknown)
    if missing:
        log.warning("Registry columns missing in CSV: %s", missing)
    for required in (URL_COLUMN, LABEL_COLUMN):
        if required not in header:
            raise DatasetError(f"Required column {required!r} is missing from {csv_path}")
    usecols = [URL_COLUMN, LABEL_COLUMN] + [c for c in DISPUTED_COLUMNS if c in header]
    df = pd.read_csv(csv_path, usecols=usecols)
    df.index.name = "row_id"
    return df


def validate_and_encode_target(df: pd.DataFrame) -> pd.DataFrame:
    """label (0=phishing, 1=legitimate) -> is_phishing (1=phishing). Перевіряє значення."""
    label = pd.to_numeric(df[LABEL_COLUMN], errors="coerce")
    if label.isna().any():
        raise DatasetError(f"label contains {int(label.isna().sum())} missing/non-numeric values")
    bad = sorted(set(label.unique()) - {0, 1})
    if bad:
        raise DatasetError(f"label has unexpected values: {bad} (expected only 0 and 1)")
    out = df.copy()
    out["is_phishing"] = (1 - label).astype(int)  # ІНВЕРСІЯ: у наборі 0 = phishing
    assert ((out["is_phishing"] == 1) == (label == 0)).all()
    return out.drop(columns=[LABEL_COLUMN])


def build_feature_table(df: pd.DataFrame, max_url_length: int, strip_www: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Рахує ознаки з сирого URL.

    Рядки, які не вдалося розібрати, відкидаються; причини рахуються ОКРЕМО ПО КЛАСАХ
    (відкидання, скажімо, надто довгих URL лише в одного класу зміщує набір).
    Також рахується, у скількох рядках схему довелося припустити (у PhiUSIIL очікується ~0).
    """
    records: list[dict[str, Any]] = []
    failures: Counter[tuple[str, int]] = Counter()
    scheme_assumed = Counter[int]()
    for row_id, url, y in zip(df.index, df[URL_COLUMN], df["is_phishing"]):
        try:
            parsed = normalize_url(url, max_length=max_url_length)
            rec = features_from_parsed(parsed, strip_www=strip_www)
        except InvalidURLError as exc:
            failures[(exc.reason, int(y))] += 1
            continue
        except Exception as exc:  # непередбачений збій на одному рядку не має валити весь запуск
            failures[(f"unexpected:{type(exc).__name__}", int(y))] += 1
            continue
        if parsed.scheme_assumed:
            scheme_assumed[int(y)] += 1
        rec["row_id"] = row_id
        rec["_dedup_key"] = dedup_key(parsed)
        rec["group"] = group_key(parsed)
        records.append(rec)
    if not records:
        raise DatasetError("no URL could be parsed; check the URL column")
    feats = pd.DataFrame.from_records(records).set_index("row_id")
    out = df.loc[feats.index, [URL_COLUMN, "is_phishing"] + [c for c in df.columns if c in DISPUTED_COLUMNS]].copy()
    out = out.rename(columns={URL_COLUMN: "url", **{c: REF_PREFIX + c for c in DISPUTED_COLUMNS}})

    by_reason: dict[str, dict[str, int]] = {}
    for (reason, y), n in failures.items():
        by_reason.setdefault(reason, {"legitimate": 0, "phishing": 0})["phishing" if y else "legitimate"] = n
    info = {
        "failures_by_reason_and_class": by_reason,
        "failures_total": int(sum(failures.values())),
        "scheme_assumed_rows": {"legitimate": scheme_assumed.get(0, 0), "phishing": scheme_assumed.get(1, 0)},
    }
    return out.join(feats), info


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Видаляє дублікати за нормалізованим ключем; ключі з протилежними мітками видаляються повністю."""
    stats = {"rows_before": int(len(df)), "exact_url_duplicates": int(df["url"].duplicated().sum())}
    labels_per_key = df.groupby("_dedup_key")["is_phishing"].nunique()
    conflicting = labels_per_key[labels_per_key > 1].index
    stats["conflicting_keys"] = int(len(conflicting))
    df = df[~df["_dedup_key"].isin(conflicting)]
    stats["rows_dropped_conflicting"] = stats["rows_before"] - int(len(df))
    before = len(df)
    df = df.drop_duplicates(subset="_dedup_key", keep="first")
    stats["normalized_duplicates_dropped"] = int(before - len(df))
    stats["rows_after"] = int(len(df))
    return df, stats


def run_prepare(cfg: Config) -> Path:
    """Повний цикл підготовки. Повертає шлях до dataset.parquet."""
    raw_csv = cfg.paths.raw_csv
    raw = load_raw(raw_csv)
    log.info("Loaded %d rows from %s", len(raw), raw_csv)

    raw = validate_and_encode_target(raw)
    label_counts = raw["is_phishing"].value_counts().to_dict()
    log.info("Target (is_phishing) counts: %s", label_counts)

    table, failures = build_feature_table(raw, cfg.features.max_url_length, cfg.features.strip_www)
    log.info("Feature extraction: %d ok, %d failed: %s", len(table), failures["failures_total"],
             failures["failures_by_reason_and_class"])
    if failures["failures_total"] > 0.01 * len(raw):
        log.warning("More than 1%% of rows failed feature extraction: inspect audit.json before training")
    if sum(failures["scheme_assumed_rows"].values()) > 0:
        log.warning("Some dataset URLs have no scheme (scheme assumed http): %s", failures["scheme_assumed_rows"])

    table, dedup_stats = deduplicate(table)
    log.info("Deduplication: %s", dedup_stats)

    table = table.drop(columns=["_dedup_key"])
    table["split"] = assign_splits(
        table["group"], table["is_phishing"],
        n_folds=cfg.data.n_folds, fold_counts=cfg.data.fold_counts, seed=cfg.data.seed,
    )
    table = table.reset_index()

    # --- аудит (одноознакова відокремленість — лише на train) ---
    train = table[table["split"] == "train"]
    numeric = [f for f in FEATURE_NAMES if f != "tld"]
    ref_cols = [c for c in table.columns if c.startswith(REF_PREFIX)]
    thr = cfg.data.leakage_auc_threshold
    audit_report = {
        "created_utc": utc_now_iso(),
        "raw_rows": int(len(raw)),
        "raw_label_counts_is_phishing": {str(k): int(v) for k, v in label_counts.items()},
        "extraction": failures,
        "deduplication": dedup_stats,
        "class_balance": audit_mod.class_balance(table),
        "domains": audit_mod.domain_audit(table),
        "distribution_by_class_train_only": audit_mod.distribution_by_class(train),
        "single_feature_auc_own_features_train_only": audit_mod.single_feature_auc(train, numeric, thr),
        "single_feature_auc_disputed_reference_columns_train_only": audit_mod.single_feature_auc(train, ref_cols, thr),
        "constant_features_train": audit_mod.constant_features(train, numeric),
        "auc_flag_threshold": thr,
        "note": "flag_review = перевірити вручну; це не доказ витоку і не автоматичне виключення.",
    }
    write_json(cfg.paths.results_dir / "data_audit" / "audit.json", audit_report)

    out_dir = cfg.paths.processed_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet = out_dir / "dataset.parquet"
    table.to_parquet(parquet, index=False)
    write_json(out_dir / "prepare_meta.json", {
        "created_utc": utc_now_iso(),
        "raw_csv": str(raw_csv),
        "raw_csv_sha256": sha256_file(raw_csv),
        "seed": cfg.data.seed,
        "n_folds": cfg.data.n_folds,
        "fold_counts": cfg.data.fold_counts,
        "rows": int(len(table)),
        "split_rows": table["split"].value_counts().to_dict(),
        "features": list(FEATURE_NAMES),
        "feature_options": {"strip_www": cfg.features.strip_www},
        "libraries": library_versions(),
    })
    log.info("Saved %s (%d rows). Audit: %s", parquet, len(table), cfg.paths.results_dir / "data_audit" / "audit.json")
    return parquet


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging(cfg.paths.results_dir / "data_audit" / "prepare.log")
    try:
        run_prepare(cfg)
    except DatasetError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


if __name__ == "__main__":
    main()
