import pytest

from phishguard.features.normalize import InvalidURLError, UnsupportedSchemeError, normalize_url


def test_basic_https():
    p = normalize_url("https://Example.COM/Path?x=1#f")
    assert p.host == "example.com" and p.scheme == "https" and not p.scheme_assumed
    assert p.path == "/Path" and p.query == "x=1" and p.fragment == "f"


def test_missing_scheme_is_assumed_and_flagged():
    p = normalize_url("example.com/a")
    assert p.scheme == "http" and p.scheme_assumed and p.normalized == "http://example.com/a"


def test_strip_whitespace_and_trailing_dot():
    assert normalize_url("  http://a.com./x \n").host == "a.com"


def test_userinfo_and_port():
    p = normalize_url("http://user:pw@evil.com:8080/x")
    assert p.userinfo == "user:pw" and p.host == "evil.com" and p.port == 8080


def test_port_without_scheme_is_not_opaque_scheme():
    assert normalize_url("localhost:8080/x").port == 8080


def test_ipv6():
    assert normalize_url("http://[::1]:80/").host == "::1"


@pytest.mark.parametrize("bad", ["", "   ", None, 123, "http://", "http://a b.com", "http://a.com/\x00", "http://[::1/"])
def test_invalid(bad):
    with pytest.raises(InvalidURLError):
        normalize_url(bad)


@pytest.mark.parametrize("bad", ["javascript:alert(1)", "ftp://x.com", "data:text/html,hi", "mailto:a@b.c", "file:///etc/passwd"])
def test_unsupported_scheme(bad):
    with pytest.raises(UnsupportedSchemeError):
        normalize_url(bad)


def test_too_long():
    with pytest.raises(InvalidURLError) as e:
        normalize_url("http://a.com/" + "x" * 3000, max_length=2048)
    assert e.value.reason == "too_long"
