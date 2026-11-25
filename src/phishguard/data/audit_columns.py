"""Аудит стовпців реального CSV: структура + збіг «URL_DERIVED» стовпців з нашими ознаками.

    python -m phishguard.data.audit_columns --config configs/default.yaml

Пише docs/column_audit.md (таблиця класифікації) і results/column_audit/agreement.csv.
Якщо власна ознака збігається зі стовпцем набору не повністю, це не помилка: це означає,
що визначення відрізняється, а модель все одно використовує власну ознаку.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from phishguard.config import load_config
from phishguard.data.columns import COLUMN_BY_NAME, COLUMNS, Category, render_markdown
from phishguard.features.extractor import extract_features
from phishguard.features.normalize import InvalidURLError
from phishguard.utils import setup_logging

log = logging.getLogger(__name__)


def compare_with_dataset(csv_path: Path, sample: int, seed: int, max_len: int) -> pd.DataFrame:
    """Порівнює стовпці URL_DERIVED із власними ознаками на вибірці рядків."""
    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    pairs = [(c.name, c.own_feature) for c in COLUMNS
             if c.category is Category.URL_DERIVED and c.own_feature and c.name in header and c.name not in ("TLD",)]
    cols = ["URL"] + sorted({n for n, _ in pairs})
    df = pd.read_csv(csv_path, usecols=cols)
    df = df.sample(min(sample, len(df)), random_state=seed)

    feats, keep = [], []
    for i, url in zip(df.index, df["URL"]):
        try:
            feats.append(extract_features(url, max_length=max_len))
            keep.append(i)
        except InvalidURLError:
            continue
    own = pd.DataFrame(feats, index=keep)
    df = df.loc[keep]

    rows = []
    for ds_col, own_col in pairs:
        a = pd.to_numeric(df[ds_col], errors="coerce").to_numpy(dtype=float)
        b = own[own_col].to_numpy(dtype=float)
        ok = ~np.isnan(a)
        corr = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 2 and a[ok].std() > 0 and b[ok].std() > 0 else None
        rows.append({
            "dataset_column": ds_col, "own_feature": own_col,
            "exact_match_share": float(np.isclose(a[ok], b[ok], rtol=1e-6, atol=1e-9).mean()),
            "pearson_corr": corr, "n": int(ok.sum()),
        })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--sample", type=int, default=20000)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    setup_logging()

    docs = Path("docs/column_audit.md")
    docs.parent.mkdir(parents=True, exist_ok=True)
    docs.write_text(render_markdown(), encoding="utf-8")
    log.info("Wrote %s", docs)

    csv_path = cfg.paths.raw_csv
    if not csv_path.exists():
        raise SystemExit(f"Dataset not found at {csv_path}; registry table was written, CSV checks skipped.")

    header = pd.read_csv(csv_path, nrows=0).columns.tolist()
    log.info("CSV columns: %d", len(header))
    log.info("Not in registry: %s", [c for c in header if c not in COLUMN_BY_NAME])
    log.info("Registry but not in CSV: %s", [c for c in COLUMN_BY_NAME if c not in header])

    report = compare_with_dataset(csv_path, args.sample, cfg.data.seed, cfg.features.max_url_length)
    out = cfg.paths.results_dir / "column_audit" / "agreement.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(out, index=False)
    print(report.to_string(index=False))
    log.info("Wrote %s", out)


if __name__ == "__main__":
    main()
