"""Регресія: https://shool vs https://www.shool (протилежні оцінки, SHAP host_has_www).

Причина — не помилка SHAP/API, а ярлик набору: у PhiUSIIL 100 % легітимних URL мають 'www.'.
Ці тести фіксують: (1) коректні значення host_has_www; (2) що SHAP показує саме ті значення, які
отримала модель, і зіставляє їх із правильними ознаками; (3) що API і SHAP використовують один і
той самий набір ознак; (4) www-інваріантний режим (features.strip_www) і захист від розбіжностей
metadata/модель/підготовлені дані.

Мікромоделі навчаються на кількох СИНТЕТИЧНИХ URL — лише для перевірки коду, не якості.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostClassifier, Pool
from fastapi.testclient import TestClient

from phishguard.api.app import create_app
from phishguard.bundle import BundleError, ModelBundle, load_bundle
from phishguard.config import FeaturesConfig, load_config
from phishguard.explainability.shap_values import compute_shap, explain_local
from phishguard.features.extractor import (
    CATEGORICAL_FEATURES, FEATURE_NAMES, WWW_FEATURES, active_feature_names, extract_features,
)
from phishguard.features.normalize import normalize_url, strip_www_prefix
from phishguard.prediction.predictor import PhishGuardPredictor
from phishguard.risk.calibration import Calibrator
from phishguard.risk.policy import RiskPolicy
from phishguard.utils import read_json, write_json

PAIR = ("https://shool", "https://www.shool")


# ---------------------------------------------------------------- значення ознак

def test_host_has_www_values():
    assert extract_features("https://shool")["host_has_www"] == 0
    assert extract_features("https://www.shool")["host_has_www"] == 1
    assert extract_features("https://WWW.Example.com/x")["host_has_www"] == 1  # хост у нижньому регістрі
    assert extract_features("https://wwwexample.com")["host_has_www"] == 0
    assert extract_features("https://www2.example.com")["host_has_www"] == 0


def test_pair_features_differ_only_by_www_prefix():
    a, b = (extract_features(u) for u in PAIR)
    assert a["tld"] == b["tld"] == "none"  # 'shool' — не публічний суфікс
    assert a["domain_label_length"] == b["domain_label_length"] == 5
    assert (b["host_length"] - a["host_length"], b["url_length"] - a["url_length"]) == (4, 4)
    assert (a["host_num_subdomains"], b["host_num_subdomains"]) == (0, 1)


@pytest.mark.parametrize("with_www,without", [
    ("https://www.shool", "https://shool"),
    ("https://www.example.co.uk/a/b?q=1#f", "https://example.co.uk/a/b?q=1#f"),
    ("http://user:pw@WWW.Example.com:8080/Path", "http://user:pw@Example.com:8080/Path"),
    ("www.example.com/login", "example.com/login"),  # без схеми
])
def test_strip_www_makes_features_identical(with_www, without):
    a = extract_features(with_www, strip_www=True)
    b = extract_features(without, strip_www=True)
    assert a == b
    assert b == extract_features(without)  # для URL без www режим нічого не змінює
    assert a["host_has_www"] == 0


@pytest.mark.parametrize("url", ["http://www", "https://wwwx.com/", "https://192.168.0.1/www.x", "https://a.www.com"])
def test_strip_www_leaves_other_hosts_alone(url):
    p = normalize_url(url)
    assert strip_www_prefix(p) == p


def test_strip_www_only_touches_host_not_path():
    p = strip_www_prefix(normalize_url("https://www.a.com/www.b/?u=www.c"))
    assert p.host == "a.com" and p.normalized == "https://a.com/www.b/?u=www.c"


# ---------------------------------------------------------------- мікробандли

def _urls(seed: int = 0) -> tuple[list[str], list[int]]:
    """Легітимні — завжди з www (як у PhiUSIIL), фішинг — 50/50."""
    rng = random.Random(seed)
    words = ["alpha", "beta", "gamma", "delta", "nova", "terra", "luna", "sol", "shool", "omega"]
    urls, ys = [], []
    for i in range(240):
        phish = i % 2 == 0
        host = f"{rng.choice(words)}{rng.choice(words)}{i}.{rng.choice(['com', 'org', 'net'])}"
        www = "www." if (not phish or rng.random() < 0.5) else ""
        path = "/" + "/".join(rng.choice(words) for _ in range(rng.randint(0, 3))) if phish else ""
        urls.append(f"https://{www}{host}{path}")
        ys.append(int(phish))
    return urls, ys


def _make_bundle(strip_www: bool) -> ModelBundle:
    urls, ys = _urls()
    excl = list(WWW_FEATURES) if strip_www else []
    names = active_feature_names([], excl)
    cats = [c for c in CATEGORICAL_FEATURES if c in names]
    X = pd.DataFrame([extract_features(u, strip_www=strip_www) for u in urls])[names]
    model = CatBoostClassifier(iterations=40, depth=3, random_seed=0, verbose=0, allow_writing_files=False,
                               thread_count=1)
    model.fit(Pool(X, label=ys, cat_features=cats))
    return ModelBundle(
        model=model, feature_names=names, cat_features=cats,
        calibrator=Calibrator("sigmoid", {"a": 1.0, "b": 0.0}),
        policy=RiskPolicy(0.3, 0.7, 0.01, 0.01, 0.95),
        metadata={"run_id": f"tiny_strip{int(strip_www)}", "trained_at": None,
                  "feature_options": {"strip_www": strip_www}},
    )


@pytest.fixture(scope="module")
def bundle() -> ModelBundle:
    return _make_bundle(strip_www=False)


@pytest.fixture(scope="module")
def bundle_inv() -> ModelBundle:
    return _make_bundle(strip_www=True)


# ---------------------------------------------------------------- SHAP == вхід моделі

@pytest.mark.parametrize("url", PAIR)
def test_shap_values_are_the_model_input(bundle, url):
    X = bundle.features_frame(normalize_url(url))
    assert list(X.columns) == bundle.feature_names == list(bundle.model.feature_names_)
    exp = explain_local(bundle, X, top_k=len(bundle.feature_names))
    values, base = compute_shap(bundle, X)
    p_raw, _ = bundle.predict_scores(X)
    # адитивність: SHAP пояснює саме той прогноз, який повертає API
    assert exp.raw_log_odds == pytest.approx(np.log(p_raw[0] / (1 - p_raw[0])), abs=1e-6)
    assert {c.feature for c in exp.contributions} == set(bundle.feature_names)
    for c in exp.contributions:
        i = bundle.feature_names.index(c.feature)
        fed = X.iloc[0, i]
        assert c.value == (fed if isinstance(fed, str) else float(fed)), c.feature
        assert c.shap == pytest.approx(values[0, i]), c.feature
    www = next(c for c in exp.contributions if c.feature == "host_has_www")
    assert www.value == (1.0 if "www." in url else 0.0)


def test_shap_mapping_survives_shuffled_columns(bundle):
    X = bundle.features_frame(normalize_url("https://www.shool/a/b?x=1"))
    shuffled = X[list(reversed(X.columns))]
    a = explain_local(bundle, X, top_k=len(X.columns))
    b = explain_local(bundle, shuffled, top_k=len(X.columns))
    assert [(c.feature, c.value, round(c.shap, 9)) for c in a.contributions] == \
           [(c.feature, c.value, round(c.shap, 9)) for c in b.contributions]
    assert bundle.predict_scores(X)[0] == pytest.approx(bundle.predict_scores(shuffled)[0])


def test_predictor_feeds_same_frame_to_model_and_shap(bundle, monkeypatch):
    seen: list[pd.DataFrame] = []
    real = ModelBundle.make_pool

    def spy(self, X):
        seen.append(X.copy())
        return real(self, X)

    monkeypatch.setattr(ModelBundle, "make_pool", spy)
    PhishGuardPredictor(bundle).analyze("https://shool", explain=True)
    assert len(seen) == 2  # predict_scores + compute_shap
    pd.testing.assert_frame_equal(seen[0], seen[1])
    assert list(seen[0].columns) == bundle.feature_names


@pytest.mark.parametrize("which", ["bundle", "bundle_inv"])
def test_api_explanation_matches_features(which, request, tmp_path):
    b: ModelBundle = request.getfixturevalue(which)
    b.save(tmp_path / "m")
    with TestClient(create_app(model_dir=tmp_path / "m")) as client:
        for url in PAIR:
            body = client.post("/v1/analyze", json={"url": url, "explain": True}).json()
            expected = b.features_frame(normalize_url(url)).iloc[0]
            contribs = body["explanation"]["contributions"]
            assert contribs and {c["feature"] for c in contribs} <= set(b.feature_names)
            for c in contribs:
                v = expected[c["feature"]]
                assert c["value"] == (v if isinstance(v, str) else pytest.approx(float(v)))


# ---------------------------------------------------------------- www-інваріантний режим

def test_invariant_bundle_gives_same_score_for_pair(bundle_inv):
    assert "host_has_www" not in bundle_inv.feature_names
    pred = PhishGuardPredictor(bundle_inv)
    a, b = (pred.analyze(u, explain=True) for u in PAIR)
    assert a["scores"] == b["scores"] and a["decision"] == b["decision"]
    assert a["explanation"]["contributions"] == b["explanation"]["contributions"]


def test_old_bundle_without_feature_options_keeps_its_features(bundle, tmp_path):
    bundle.save(tmp_path / "old")
    meta = read_json(tmp_path / "old" / "metadata.json")
    meta.pop("feature_options")
    write_json(tmp_path / "old" / "metadata.json", meta)
    old = load_bundle(tmp_path / "old")
    assert old.feature_options == {"strip_www": False}
    assert old.features_frame(normalize_url("https://www.shool"))["host_has_www"].item() == 1


# ---------------------------------------------------------------- узгодженість metadata / модель / дані

def test_load_bundle_rejects_feature_order_mismatch(bundle, tmp_path):
    bundle.save(tmp_path / "m")
    meta = read_json(tmp_path / "m" / "metadata.json")
    names = meta["feature_names"]
    names[0], names[1] = names[1], names[0]
    write_json(tmp_path / "m" / "metadata.json", meta)
    with pytest.raises(BundleError, match="feature_names"):
        load_bundle(tmp_path / "m")


def test_load_bundle_rejects_cat_feature_mismatch(bundle, tmp_path):
    bundle.save(tmp_path / "m")
    meta = read_json(tmp_path / "m" / "metadata.json")
    meta["cat_features"] = []
    write_json(tmp_path / "m" / "metadata.json", meta)
    with pytest.raises(BundleError, match="cat_features"):
        load_bundle(tmp_path / "m")


def test_bundle_rejects_prepared_data_with_other_options(bundle, bundle_inv):
    bundle.check_prepared_meta({"feature_options": {"strip_www": False}})
    bundle.check_prepared_meta({})  # старий prepare_meta без запису = strip_www false
    with pytest.raises(BundleError):
        bundle.check_prepared_meta({"feature_options": {"strip_www": True}})
    with pytest.raises(BundleError):
        bundle_inv.check_prepared_meta({})


def test_config_requires_excluding_www_feature():
    with pytest.raises(ValueError, match="host_has_www"):
        FeaturesConfig(strip_www=True)
    FeaturesConfig(strip_www=True, exclude_features=["host_has_www"])
    cfg = load_config("configs/default.yaml")
    assert cfg.features.strip_www is True and "host_has_www" in cfg.features.exclude_features


def test_training_detects_stale_strip_www(tmp_path):
    from phishguard.training.train import check_prepared_data_is_current

    cfg = load_config("configs/default.yaml")
    cfg.paths.processed_dir = tmp_path
    meta = {"seed": cfg.data.seed, "n_folds": cfg.data.n_folds, "fold_counts": cfg.data.fold_counts,
            "features": list(FEATURE_NAMES), "feature_options": {"strip_www": False}}
    write_json(Path(tmp_path) / "prepare_meta.json", meta)
    with pytest.raises(RuntimeError, match="strip_www"):
        check_prepared_data_is_current(cfg, list(FEATURE_NAMES))
    meta["feature_options"]["strip_www"] = True
    write_json(Path(tmp_path) / "prepare_meta.json", meta)
    check_prepared_data_is_current(cfg, list(FEATURE_NAMES))


# ---------------------------------------------------------------- реальна модель (якщо є локально)

REAL = Path("models/phishguard_gpu_03")


@pytest.mark.skipif(not (REAL / "model.cbm").exists(), reason="production model not available")
def test_real_model_consistency_and_documented_shortcut():
    b = load_bundle(REAL)  # валідує metadata vs модель
    assert b.feature_names == list(FEATURE_NAMES) and b.cat_features == ["tld"]
    pred = PhishGuardPredictor(b)
    no_www, www = (pred.analyze(u, explain=True) for u in PAIR)
    c = {x["feature"]: x for x in no_www["explanation"]["contributions"]}["host_has_www"]
    assert c["value"] == 0.0 and c["shap"] > 0  # екран показує «ні (0)», а не помилкове значення
    # Задокументований дефект ЦІЄЇ моделі (ярлик PhiUSIIL): лікується лише перенавчанням зі strip_www.
    assert no_www["scores"]["phishing"] > 0.9 and www["scores"]["phishing"] < 0.1
