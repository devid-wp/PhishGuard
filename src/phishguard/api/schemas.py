"""Pydantic-схеми API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class AnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="URL для аналізу (рядок; не завантажується)")
    explain: bool = Field(False, description="Додати локальні SHAP-пояснення")


class Scores(BaseModel):
    phishing: float
    legitimate: float
    phishing_uncalibrated: float
    legitimate_uncalibrated: float


class Thresholds(BaseModel):
    legitimate_max: float | None
    phishing_min: float | None


class ModelInfo(BaseModel):
    run_id: str | None
    trained_at: str | None


class AnalyzeResponse(BaseModel):
    url_normalized: str
    decision: Literal["legitimate", "phishing", "uncertain"]
    risk_level: Literal["low", "medium", "high"]
    scores: Scores
    thresholds: Thresholds
    warnings: list[str]
    explanation: dict[str, Any] | None
    model: ModelInfo
    disclaimer: str


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: Literal["ok"]
    model_loaded: bool
    run_id: str | None = None
