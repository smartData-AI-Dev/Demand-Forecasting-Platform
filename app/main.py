from __future__ import annotations

from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.data_gen import ThresholdConfig
from app.ml_models import ESSModelService, HSSModelService
from app.pii_redactor import redact_text_gemini, redact_text_regex


BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="ESS & HSS Demand Forecasting Platform", version="1.0.0")

ess_service = ESSModelService()
hss_service = HSSModelService()


class ESSPredictRequest(BaseModel):
    flower_type: str = Field("Red Rose")
    hub: str = Field("Central Hub")
    day_of_week: int = Field(4, ge=0, le=6)
    month: int = Field(12, ge=1, le=12)
    is_special_event: int = Field(0, ge=0, le=1)
    avg_temp_c: float = Field(22.0, ge=-5.0, le=50.0)
    prev_day_sales: int = Field(210, ge=0)
    rolling_7d_avg_sales: float = Field(205.0, ge=0.0)
    prev_day_wastage: int = Field(18, ge=0)
    safety_buffer_pct: float = Field(5.0, ge=0.0, le=50.0)


class ESSTrainRequest(BaseModel):
    num_days: int = Field(60, ge=14, le=730)
    seed: int = Field(42)


class HSSPredictRequest(BaseModel):
    spo2: float = Field(93.0, ge=50.0, le=100.0)
    systolic_bp: float = Field(152.0, ge=60.0, le=260.0)
    diastolic_bp: float = Field(94.0, ge=30.0, le=160.0)
    heart_rate: float = Field(102.0, ge=25.0, le=220.0)
    resp_rate: float = Field(22.0, ge=6.0, le=60.0)
    temperature_c: float = Field(37.9, ge=33.0, le=43.0)
    age: int = Field(62, ge=1, le=120)


class HSSTrainRequest(BaseModel):
    num_records: int = Field(400, ge=100, le=10000)
    seed: int = Field(42)


class HSSRedactRequest(BaseModel):
    text: str = Field(..., min_length=1)
    use_gemini: bool = Field(False)
    gemini_api_key: str | None = Field(None)
    gemini_model: str = Field("gemini-2.5-flash")


class HSSThresholdUpdateRequest(BaseModel):
    thresholds: ThresholdConfig
    retrain: bool = True


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/ess/summary")
def ess_summary():
    return ess_service.summary()


@app.post("/api/ess/predict")
def ess_predict(req: ESSPredictRequest):
    return ess_service.predict_po(req.model_dump())


@app.post("/api/ess/retrain")
def ess_retrain(req: ESSTrainRequest):
    metrics = ess_service.train(num_days=req.num_days, seed=req.seed)
    return {"metrics": metrics, "summary": ess_service.summary()}


@app.get("/api/hss/summary")
def hss_summary():
    return hss_service.summary()


@app.post("/api/hss/predict")
def hss_predict(req: HSSPredictRequest):
    return hss_service.predict_risk(req.model_dump())


@app.post("/api/hss/thresholds")
def hss_update_thresholds(req: HSSThresholdUpdateRequest):
    metrics = hss_service.update_thresholds(req.thresholds, retrain=req.retrain)
    return {"metrics": metrics, "summary": hss_service.summary()}


@app.post("/api/hss/retrain")
def hss_retrain(req: HSSTrainRequest):
    metrics = hss_service.train(num_records=req.num_records, seed=req.seed)
    return {"metrics": metrics, "summary": hss_service.summary()}


@app.post("/api/hss/redact")
def hss_redact(req: HSSRedactRequest):
    if req.use_gemini:
        return redact_text_gemini(req.text, api_key=req.gemini_api_key, model=req.gemini_model)
    redacted, found = redact_text_regex(req.text)
    return {
        "redacted_text": redacted,
        "method": "regex",
        "pii_types_detected": found,
    }


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))

