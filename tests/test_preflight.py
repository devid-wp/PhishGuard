"""Перевірки підготовки до реального навчання. НІЯКОГО навчання тут немає."""

import json
import socket
from pathlib import Path

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from phishguard.api.app import create_app
from phishguard.config import load_config
from phishguard.data.columns import Category, COLUMNS
from phishguard.data.prepare import run_prepare
from phishguard.evaluation.evaluate import guard_repeated_test_eval
from phishguard.features import FEATURE_NAMES, extract_features
from phishguard.training import train as tr


@pytest.fixture()
def prepared(synthetic_cfg):
    run_prepare(synthetic_cfg)
    return synthetic_cfg


# ---- URL-only / відсутність мережі ----
def test_feature_extraction_makes_no_network_calls(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket, "socket", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    for url in ["https://www.example.com/a?b=1", "http://sub.example.co.uk", "http://1.2.3.4/x", "xn--e1afmkfd.xn--p1ai"]:
        assert list(extract_features(url)) == list(FEATURE_NAMES)


def test_no_content_or_disputed_columns_in_processed_data_features(prepared):
    df = pd.read_parquet(prepared.paths.processed_dir / "dataset.parquet")
    forbidden = {c.name for c in COLUMNS if c.category in (Category.CONTENT, Category.DISPUTED, Category.ID)}
    assert not forbidden & set(FEATURE_NAMES)
    assert not forbidden & set(df.columns)  # ref__* мають префікс і не є ознаками
    assert [c for c in df.columns if c.startswith("ref__")] == [] or all(c.startswith("ref__") for c in df.columns if c.startswith("ref__"))
    inputs = tr.prepare_training_inputs(prepared)
    assert set(inputs.feature_names) <= set(FEATURE_NAMES)


# ---- label ----
def test_label_recoding_end_to_end(prepared):
    """У синтетичному CSV фішингові хости містять '-' і мають label=0 -> is_phishing=1."""
    df = pd.read_parquet(prepared.paths.processed_dir / "dataset.parquet")
    host_has_dash = df["url"].str.extract(r"://(?:www\.)?([^/]+)")[0].str.contains("-")
    assert (df.loc[host_has_dash, "is_phishing"] == 1).all()
    assert (df.loc[~host_has_dash, "is_phishing"] == 0).all()


# ---- розбиття ----
def test_no_group_overlap_across_all_four_splits(prepared):
    df = pd.read_parquet(prepared.paths.processed_dir / "dataset.parquet")
    tr.assert_groups_disjoint(df)
    assert set(df["split"]) == {"train", "val", "calib", "test"}
    bad = df.copy()
    g = bad.loc[bad["split"] == "train", "group"].iloc[0]
    bad.loc[bad["split"] == "test", "group"] = g  # навмисний витік
    with pytest.raises(RuntimeError, match="shared"):
        tr.assert_groups_disjoint(bad)


# ---- test не використовується ----
def test_training_inputs_exclude_test_rows(prepared):
    inputs = tr.prepare_training_inputs(prepared)
    assert set(inputs.frames) == {"train", "val", "calib"}
    test_ids = set(pd.read_parquet(prepared.paths.processed_dir / "dataset.parquet",
                                   filters=[("split", "==", "test")])["row_id"])
    for part in inputs.frames.values():
        assert not test_ids & set(part["row_id"])


def test_train_module_reads_parquet_only_with_test_filter():
    src = Path(tr.__file__).read_text()
    assert src.count("read_parquet") == 1 and '("split", "!=", "test")' in src


def test_stale_prepared_data_is_rejected(prepared):
    meta_path = prepared.paths.processed_dir / "prepare_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["seed"] = 999
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="stale"):
        tr.prepare_training_inputs(prepared)


def test_test_eval_cannot_be_silently_repeated(tmp_path):
    out = tmp_path / "eval_test"
    out.mkdir()
    guard_repeated_test_eval(out, "test", allow_repeat=False)  # ще немає metrics.json: дозволено
    (out / "metrics.json").write_text("{}")
    with pytest.raises(FileExistsError):
        guard_repeated_test_eval(out, "test", allow_repeat=False)
    guard_repeated_test_eval(out, "test", allow_repeat=True)
    guard_repeated_test_eval(out, "val", allow_repeat=False)  # val/calib не обмежуються


# ---- RUN_ID і збереження ----
@pytest.mark.parametrize("bad", ["../x", "a/b", "", ".hidden", "a b", "x" * 80, "a..b"])
def test_invalid_run_ids(bad):
    with pytest.raises(ValueError):
        tr.validate_run_id(bad)


def test_valid_run_id():
    assert tr.validate_run_id("gpu_run1-2026.11") == "gpu_run1-2026.11"


def test_existing_run_dir_not_overwritten(prepared):
    (prepared.paths.models_dir / "r1").mkdir(parents=True)
    with pytest.raises(FileExistsError):
        tr.run_training(prepared, run_id="r1")
    (prepared.paths.results_dir / "r2").mkdir(parents=True)  # лишився від невдалого запуску
    with pytest.raises(FileExistsError):
        tr.run_training(prepared, run_id="r2")


def test_check_mode_validates_without_training_or_writing(prepared):
    assert tr.run_training(prepared, run_id="chk", check_only=True) is None
    assert not (prepared.paths.models_dir / "chk").exists()
    assert not (prepared.paths.results_dir / "chk").exists()


# ---- конфігурації ----
def test_remote_gpu_config():
    cfg = load_config("configs/remote_gpu.yaml")
    assert cfg.training.task_type == "GPU" and cfg.training.devices == "0"
    assert cfg.training.n_trials == 40 and cfg.training.iterations == 3000  # успадковано
    kw = tr._make_model(cfg, dict(cfg.training.baseline_params)).get_params()
    assert kw["task_type"] == "GPU" and kw["devices"] == "0" and "thread_count" not in kw
    assert kw["bootstrap_type"] == "Bayesian" and kw["allow_writing_files"] is False


def test_cpu_model_config_and_ablation_extends():
    cfg = load_config("configs/default.yaml")
    kw = tr._make_model(cfg, dict(cfg.training.baseline_params)).get_params()
    assert kw["task_type"] == "CPU" and kw.get("thread_count", -1) == -1 and kw["random_seed"] == 42
    abl = load_config("experiments/ablation_no_keywords.yaml")
    assert abl.features.exclude_groups == ["keywords"] and abl.training.n_trials == cfg.training.n_trials


def test_config_extends_works_from_other_cwd(tmp_path, monkeypatch):
    repo = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert load_config(repo / "configs/remote_gpu.yaml").training.task_type == "GPU"


def test_gpu_preflight_fails_clearly_without_gpu(monkeypatch):
    cfg = load_config("configs/remote_gpu.yaml")
    import catboost.utils as cu
    monkeypatch.setattr(cu, "get_gpu_device_count", lambda: 0)
    with pytest.raises(RuntimeError, match="0 CUDA devices"):
        tr.check_gpu(cfg)


def test_unknown_config_key_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump({"training": {"itterations": 5}}))
    with pytest.raises(Exception):
        load_config(p)


# ---- API без моделі ----
def test_api_without_model_returns_503(tmp_path):
    with TestClient(create_app(tmp_path / "missing", "configs/default.yaml")) as client:
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/v1/analyze", json={"url": "http://a.com"}).status_code == 503
