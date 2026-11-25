import json

import pandas as pd
import pytest

from phishguard.data.columns import COLUMNS, EXPECTED_N_COLUMNS
from phishguard.data.prepare import DatasetError, deduplicate, load_raw, run_prepare, validate_and_encode_target


def test_registry_has_56_unique_columns():
    names = [c.name for c in COLUMNS]
    assert len(names) == len(set(names)) == EXPECTED_N_COLUMNS


def test_label_inversion():
    df = pd.DataFrame({"URL": ["a", "b"], "label": [0, 1]})
    out = validate_and_encode_target(df)
    assert out["is_phishing"].tolist() == [1, 0]  # label 0 = phishing


def test_bad_labels_rejected():
    with pytest.raises(DatasetError):
        validate_and_encode_target(pd.DataFrame({"URL": ["a"], "label": [2]}))
    with pytest.raises(DatasetError):
        validate_and_encode_target(pd.DataFrame({"URL": ["a"], "label": [None]}))


def test_missing_dataset_message(tmp_path):
    with pytest.raises(DatasetError, match="data/raw"):
        load_raw(tmp_path / "nope.csv")


def test_dedup_drops_duplicates_and_conflicts():
    df = pd.DataFrame({
        "url": ["http://a.com/x", "https://www.a.com/x/", "http://b.com", "http://b.com", "http://c.com"],
        "_dedup_key": ["a.com/x", "a.com/x", "b.com", "b.com", "c.com"],
        "is_phishing": [0, 0, 0, 1, 1],
    })
    out, stats = deduplicate(df)
    assert out["_dedup_key"].tolist() == ["a.com/x", "c.com"]
    assert stats["conflicting_keys"] == 1 and stats["normalized_duplicates_dropped"] == 1


def test_prepare_end_to_end_no_group_leakage(synthetic_cfg):
    path = run_prepare(synthetic_cfg)
    df = pd.read_parquet(path)
    assert set(df["split"]) == {"train", "val", "calib", "test"}
    groups = df.groupby("split")["group"].agg(set)
    names = list(groups.index)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            assert not (groups[a] & groups[b])
    assert set(df["is_phishing"]) == {0, 1}
    meta = json.loads((synthetic_cfg.paths.processed_dir / "prepare_meta.json").read_text())
    assert len(meta["raw_csv_sha256"]) == 64
    audit = json.loads((synthetic_cfg.paths.results_dir / "data_audit" / "audit.json").read_text())
    assert audit["domains"]["groups_in_both_classes"] == 0
