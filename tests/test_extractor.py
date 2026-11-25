import pytest

from phishguard.features import FEATURE_NAMES, FEATURES, active_feature_names, extract_features
from phishguard.features.extractor import dedup_key, group_key
from phishguard.features.normalize import normalize_url


def test_registry_matches_extractor_output_and_order():
    feats = extract_features("https://www.example.com/a/b?x=1&y=2")
    assert list(feats) == list(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == len(FEATURES)


def test_known_values():
    f = extract_features("https://www.example.com/a/b?x=1&y=2")
    assert f["is_https"] == 1 and f["host_has_www"] == 1 and f["tld"] == "com"
    assert f["host_num_subdomains"] == 1 and f["path_depth"] == 2
    assert f["query_num_params"] == 2 and f["url_num_equals"] == 2 and f["url_num_ampersand"] == 1
    assert f["url_length"] == len("https://www.example.com/a/b?x=1&y=2")
    assert f["domain_label_length"] == len("example")


def test_multi_label_suffix():
    f = extract_features("http://a.b.example.co.uk/")
    assert f["tld"] == "co.uk" and f["host_num_subdomains"] == 2


def test_ip_hosts():
    f = extract_features("http://192.168.0.1:8080/login")
    assert f["host_is_ip"] == 1 and f["has_nondefault_port"] == 1 and f["tld"] == "none"
    g = extract_features("http://3232235777/")
    assert g["host_is_ip"] == 0 and g["host_ip_nonstandard"] == 1


def test_punycode_and_userinfo():
    f = extract_features("http://paypal.com@xn--e1afmkfd.xn--p1ai/")
    assert f["has_userinfo"] == 1 and f["host_has_punycode"] == 1 and f["url_num_at"] == 1


def test_keywords_and_encoding():
    f = extract_features("http://secure-login.example.com/verify%20account?update=1")
    assert f["kw_host"] == 2 and f["kw_path_query"] == 3 and f["url_num_encoded"] == 1


def test_deterministic_and_numeric_types():
    a, b = extract_features("https://a.com/x"), extract_features("https://a.com/x")
    assert a == b
    assert all(isinstance(v, (int, float)) for k, v in a.items() if k != "tld")


def test_no_nan_or_division_error_on_minimal_url():
    f = extract_features("http://a")
    assert f["url_length"] > 0 and f["path_depth"] == 0 and f["tld"] == "none"


def test_dedup_and_group_keys():
    k1 = dedup_key(normalize_url("https://www.Example.com/a/#top"))
    k2 = dedup_key(normalize_url("http://example.com/a"))
    assert k1 == k2
    assert group_key(normalize_url("http://x.example.co.uk/")) == "example.co.uk"
    assert group_key(normalize_url("http://a.github.io/")) != group_key(normalize_url("http://b.github.io/"))
    assert group_key(normalize_url("http://10.0.0.1/")) == "10.0.0.1"


def test_exclusion_lists():
    names = active_feature_names(exclude_groups=["keywords"], exclude_features=["tld"])
    assert "kw_host" not in names and "tld" not in names and "url_length" in names
    with pytest.raises(ValueError):
        active_feature_names(exclude_groups=["nope"])
