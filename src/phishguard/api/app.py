"""FastAPI-бекенд PhishGuard.

    PHISHGUARD_MODEL_DIR=models/<RUN_ID> uvicorn phishguard.api.app:app --host 127.0.0.1 --port 8000

Ендпоїнти: GET / (веб-інтерфейс), GET /health, POST /v1/analyze. Система аналізує тільки рядок URL
і НЕ звертається до введеного адресу.
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from phishguard.api.schemas import AnalyzeRequest, AnalyzeResponse, HealthResponse
from phishguard.bundle import BundleError
from phishguard.config import load_config
from phishguard.features.normalize import InvalidURLError
from phishguard.prediction.predictor import PhishGuardPredictor

log = logging.getLogger("phishguard.api")

STATIC_DIR = Path(__file__).parent / "static"


def create_app(model_dir: str | Path | None = None, config_path: str | Path = "configs/default.yaml") -> FastAPI:
    """Фабрика застосунку (зручна для тестів). model_dir береться з аргументу або PHISHGUARD_MODEL_DIR."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.predictor = None
        app.state.log_urls = False
        directory = model_dir or os.environ.get("PHISHGUARD_MODEL_DIR")
        try:
            cfg = load_config(config_path)
            app.state.log_urls = cfg.api.log_urls
            if directory:
                app.state.predictor = PhishGuardPredictor.from_dir(
                    directory, max_url_length=cfg.features.max_url_length, top_k=cfg.api.top_k)
                log.info("Model loaded from %s", directory)
            else:
                log.warning("PHISHGUARD_MODEL_DIR is not set: /v1/analyze will return 503")
        except (BundleError, FileNotFoundError) as exc:
            log.error("Model not loaded: %s", exc)
        yield

    app = FastAPI(title="PhishGuard", version="0.1.0", lifespan=lifespan,
                  description="Оцінка ризику фішингу за рядком URL (без завантаження сторінки).")

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        pred: PhishGuardPredictor | None = request.app.state.predictor
        return HealthResponse(status="ok", model_loaded=pred is not None,
                              run_id=pred.bundle.metadata.get("run_id") if pred else None)

    @app.post("/v1/analyze", response_model=AnalyzeResponse)
    def analyze(body: AnalyzeRequest, request: Request) -> AnalyzeResponse:
        pred: PhishGuardPredictor | None = request.app.state.predictor
        if pred is None:
            raise HTTPException(status_code=503, detail="model is not loaded")
        try:
            result = pred.analyze(body.url, explain=body.explain)
        except InvalidURLError as exc:
            raise HTTPException(status_code=422, detail={"reason": exc.reason, "message": str(exc)}) from exc
        if request.app.state.log_urls:
            log.info("analyzed %s -> %s", body.url, result["decision"])
        return AnalyzeResponse(**result)

    return app


app = create_app()
