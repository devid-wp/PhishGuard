"""[e2e, вимкнено за замовчуванням: `pytest -m e2e`]
Наскрізна перевірка на СИНТЕТИЧНИХ даних: prepare -> train -> evaluate -> predict -> API -> SHAP.
Перевіряє, що код працює, а не якість моделі."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from phishguard.api.app import create_app
from phishguard.bundle import load_bundle
from phishguard.data.prepare import run_prepare
from phishguard.evaluation.evaluate import evaluate_run
from phishguard.explainability.shap_values import compute_shap, explain_local
from phishguard.features.normalize import InvalidURLError
from phishguard.prediction.predictor import PhishGuardPredictor
from phishguard.training.train import run_training

pytestmark = pytest.mark.e2e


@pytest.fixture()
def trained(synthetic_cfg, tmp_path):
    run_prepare(synthetic_cfg)
    model_dir = run_training(synthetic_cfg, run_id="test_run")
    cfg_path = tmp_path / "cfg.yaml"
    import yaml
    cfg_path.write_text(yaml.safe_dump(synthetic_cfg.model_dump(mode="json")))
    return synthetic_cfg, model_dir, cfg_path


def test_training_refuses_overwrite(trained):
    cfg, _, _ = trained
    with pytest.raises(FileExistsError):
        run_training(cfg, run_id="test_run")


def test_artifacts_and_reproducibility(trained):
    cfg, model_dir, _ = trained
    for name in ("model.cbm", "metadata.json", "calibrator.json", "risk_policy.json", "config_used.yaml"):
        assert (model_dir / name).exists()
    # повторне навчання з тим самим seed дає ті самі оцінки
    run_training(cfg, run_id="test_run_2")
    b1, b2 = load_bundle(model_dir), load_bundle(model_dir.parent / "test_run_2")
    df = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", filters=[("split", "==", "val")]).head(50)
    assert np.allclose(b1.predict_scores(df)[0], b2.predict_scores(df)[0])


def test_evaluate_outputs(trained):
    cfg, model_dir, cfg_path = trained
    out = evaluate_run(str(cfg_path), "test_run", None, "val")
    for name in ("metrics.json", "predictions.csv", "worst_errors.csv", "error_summary_by_slice.csv", "confusion_policy.png"):
        assert (out / name).exists()


def test_shap_additivity(trained):
    cfg, model_dir, _ = trained
    bundle = load_bundle(model_dir)
    df = pd.read_parquet(cfg.paths.processed_dir / "dataset.parquet", filters=[("split", "==", "val")]).head(30)
    values, base = compute_shap(bundle, df)
    raw = bundle.model.predict(bundle.make_pool(df), prediction_type="RawFormulaVal")
    assert np.allclose(values.sum(axis=1) + base, raw, atol=1e-4)
    local = explain_local(bundle, df.head(1), top_k=5)
    assert len(local.contributions) == 5
    assert abs(local.raw_log_odds - raw[0]) < 1e-4


def test_predictor_and_api(trained):
    cfg, model_dir, cfg_path = trained
    pred = PhishGuardPredictor.from_dir(model_dir)
    res = pred.analyze("alpha-secure123.xyz/a/b/c?id=5", explain=True)
    assert res["decision"] in {"legitimate", "phishing", "uncertain"}
    assert abs(res["scores"]["phishing"] + res["scores"]["legitimate"] - 1) < 1e-9
    assert res["warnings"] and res["explanation"]["contributions"]
    with pytest.raises(InvalidURLError):
        pred.analyze("javascript:alert(1)")

    with TestClient(create_app(model_dir, cfg_path)) as client:
        assert client.get("/health").json()["model_loaded"] is True
        ok = client.post("/v1/analyze", json={"url": "https://alphabeta.com/", "explain": False})
        assert ok.status_code == 200 and ok.json()["risk_level"] in {"low", "medium", "high"}
        assert client.post("/v1/analyze", json={"url": "ftp://x.com"}).status_code == 422
        assert client.post("/v1/analyze", json={"url": ""}).status_code == 422
