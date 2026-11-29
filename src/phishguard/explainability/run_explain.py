"""Global і Local SHAP для навченого запуску: таблиці та графіки.

    python -m phishguard.explainability.run_explain --run-id <RUN_ID> [--split test] \
        [--url https://example.com/path]

Global: вибірка `explain.sample_size` рядків зі split (seed фіксований).
Local: для --url, а також для кількох найвпевненіших помилок (якщо є evaluation/worst_errors).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from phishguard.bundle import ModelBundle, load_bundle  # noqa: E402
from phishguard.config import load_config  # noqa: E402
from phishguard.explainability.shap_values import compute_shap, explain_local, global_importance  # noqa: E402
from phishguard.features.normalize import normalize_url  # noqa: E402
from phishguard.training.train import validate_run_id  # noqa: E402
from phishguard.utils import read_json, setup_logging, write_json  # noqa: E402

log = logging.getLogger(__name__)


def _numeric_view(bundle: ModelBundle, X: pd.DataFrame) -> pd.DataFrame:
    """Числове подання для кольору на beeswarm (категорії -> коди; колір для них умовний)."""
    out = X[bundle.feature_names].copy()
    for c in bundle.cat_features:
        out[c] = out[c].astype("category").cat.codes
    return out.astype(float)


def plot_global(bundle: ModelBundle, X: pd.DataFrame, values: np.ndarray, base: float, out_dir: Path) -> None:
    import shap

    expl = shap.Explanation(values=values, base_values=np.full(len(values), base),
                            data=_numeric_view(bundle, X).to_numpy(), feature_names=bundle.feature_names)
    shap.plots.bar(expl, max_display=20, show=False)
    plt.title("Global SHAP: середнє |SHAP| (внесок у оцінку моделі)")
    plt.tight_layout()
    plt.savefig(out_dir / "global_bar.png", dpi=150)
    plt.close()
    shap.plots.beeswarm(expl, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(out_dir / "global_beeswarm.png", dpi=150)
    plt.close()


def plot_local(bundle: ModelBundle, row: pd.DataFrame, path: Path, title: str) -> None:
    import shap

    values, base = compute_shap(bundle, row)
    expl = shap.Explanation(values=values[0], base_values=base,
                            data=_numeric_view(bundle, row).iloc[0].to_numpy(), feature_names=bundle.feature_names)
    shap.plots.waterfall(expl, max_display=12, show=False)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="test", choices=["val", "calib", "test"])
    parser.add_argument("--url", default=None, help="додатково пояснити окремий URL")
    parser.add_argument("--n-errors", type=int, default=5, help="скільки найвпевненіших помилок пояснити")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    validate_run_id(args.run_id)
    out_dir = cfg.paths.results_dir / args.run_id / f"shap_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(out_dir / "explain.log")
    bundle = load_bundle(cfg.paths.models_dir / args.run_id)

    bundle.check_prepared_meta(read_json(cfg.paths.processed_dir / "prepare_meta.json"))
    df = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", filters=[("split", "==", args.split)])
    n = min(cfg.explain.sample_size, len(df))
    sample = df.sample(n, random_state=cfg.data.seed).reset_index(drop=True)
    values, base = compute_shap(bundle, sample)
    imp = global_importance(values, bundle.feature_names)
    imp.to_csv(out_dir / "global_importance.csv", index=False)
    plot_global(bundle, sample, values, base, out_dir)
    log.info("Global SHAP on %d rows; top features:\n%s", n, imp.head(10).to_string(index=False))

    local: list[dict] = []
    if args.url:
        row = bundle.features_frame(normalize_url(args.url, max_length=cfg.features.max_url_length))
        expl = explain_local(bundle, row, cfg.explain.top_k)
        local.append({"url": args.url, **expl.to_dict()})
        plot_local(bundle, row, out_dir / "local_custom_url.png", "Local SHAP: введений URL")

    worst = cfg.paths.results_dir / args.run_id / f"eval_{args.split}" / "worst_errors.csv"
    if worst.exists() and args.n_errors > 0:
        errs = pd.read_csv(worst).head(args.n_errors)
        for i, r in errs.iterrows():
            row = bundle.features_frame(normalize_url(r["url"], max_length=cfg.features.max_url_length))
            expl = explain_local(bundle, row, cfg.explain.top_k)
            local.append({"url": r["url"], "error_type": r["error_type"], **expl.to_dict()})
            plot_local(bundle, row, out_dir / f"local_error_{i}.png", f"Local SHAP: {r['error_type']}")
    write_json(out_dir / "local_explanations.json", local)
    log.info("SHAP outputs written to %s", out_dir)


if __name__ == "__main__":
    main()
