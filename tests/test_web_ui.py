"""Веб-інтерфейс: головна сторінка і статика віддаються, API-маршрути не зачеплено (модель не потрібна)."""

from fastapi.testclient import TestClient

from phishguard.api.app import create_app


def test_index_and_static_served():
    with TestClient(create_app(model_dir=None)) as client:
        index = client.get("/")
        assert index.status_code == 200 and "text/html" in index.headers["content-type"]
        for path, ctype in (("/static/app.js", "javascript"), ("/static/styles.css", "text/css")):
            r = client.get(path)
            assert r.status_code == 200 and ctype in r.headers["content-type"]
        assert "/v1/analyze" in client.get("/static/app.js").text


def test_api_routes_unchanged():
    with TestClient(create_app(model_dir=None)) as client:
        assert client.get("/docs").status_code == 200
        paths = client.get("/openapi.json").json()["paths"]
        assert set(paths) == {"/health", "/v1/analyze"}
        assert client.get("/health").json()["model_loaded"] is False
        assert client.post("/v1/analyze", json={"url": "https://example.com"}).status_code == 503
