# Архітектура PhishGuard

```
 offline (навчання)                                         online (API)
 ───────────────────                                        ─────────────
 data/raw/*.csv                                             POST /v1/analyze {url}
     │ load_raw, validate label                                   │
     ▼                                                            ▼
 features.normalize ──► features.extractor ◄──────────────── features.normalize
     │ (єдиний код)            │                                  (той самий код)
     ▼                         ▼                                   ▼
 dedup ► group split ► data/processed/dataset.parquet        PhishGuardPredictor
     │                                                             │
     ▼ train / val / calib (test не читається)                     ▼
 training.train ─► CatBoost ─► risk.calibration ─► risk.policy     bundle: model.cbm
     │                                                │            + calibrator.json
     ▼                                                ▼            + risk_policy.json
 models/<run>/{model.cbm, calibrator.json, risk_policy.json, metadata.json}
     │                                                             │
     ▼ (окремий крок, test — один раз)                             ▼
 evaluation.evaluate ► results/<run>/eval_test/             decision + scores + risk_level
 explainability.run_explain ► results/<run>/shap_test/      + SHAP (опційно)
```

Принципи:
* **Один екстрактор** для навчання й API; реєстр `FEATURES` — єдине джерело для коду й `docs/feature_table.md`.
* **Жодних мережевих викликів** під час аналізу (DNS/HTTP відсутні; PSL — вбудований знімок).
* **Артефакти** (`ModelBundle`) самодостатні: модель, порядок ознак, калібратор і політика версіонуються разом. Калібратор і політика у JSON (не pickle).
* **API** не логує введені URL за замовчуванням (`api.log_urls: false`); довжина входу обмежена; помилки валідації → 422, немає моделі → 503.
* **Конфігурація** — YAML + pydantic (`extra = forbid`), `extends` для абляцій.

## Контракт API

`POST /v1/analyze` `{"url": str, "explain": bool}` →

```json
{
  "url_normalized": "...", "decision": "legitimate|phishing|uncertain", "risk_level": "low|medium|high",
  "scores": {"phishing": 0.0, "legitimate": 1.0, "phishing_uncalibrated": 0.0, "legitimate_uncalibrated": 1.0},
  "thresholds": {"legitimate_max": null, "phishing_min": null},
  "warnings": [], "explanation": null, "model": {"run_id": "...", "trained_at": "..."}, "disclaimer": "..."
}
```

`GET /health` → `{"status": "ok", "model_loaded": bool, "run_id": str|null}`.
