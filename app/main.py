"""
FastAPI Backend for LeadIQ – Intelligent Student Enquiry Scoring System.
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.schemas import (
    BatchEnquiryRequest,
    BatchPredictionResponse,
    EnquiryInput,
    HealthResponse,
    PredictionResponse,
)
from app.services.predictor import LeadPredictor

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("leadiq.api")

_predictor: LeadPredictor | None = None
_enquiries_cache: list[dict] | None = None


def load_predictor() -> LeadPredictor | None:
    global _predictor
    if settings.model_path.exists():
        _predictor = LeadPredictor.from_file(settings.model_path)
        logger.info("Loaded model bundle (%s) from %s", _predictor.model_type, settings.model_path)
    else:
        logger.warning("Model file not found at %s. Run scripts/train_model.py first.", settings.model_path)
        _predictor = None
    return _predictor


def get_predictor() -> LeadPredictor:
    global _predictor
    if _predictor is None:
        load_predictor()
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Scoring model is not loaded yet.")
    return _predictor


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_predictor()
    yield


app = FastAPI(
    title="LeadIQ API",
    description="Intelligent Student Enquiry Scoring System for Coaching Institutes (Task AI-C).",
    version="1.0.0",
    lifespan=lifespan,
)

allowed_origins = list(settings.cors_origins)
if settings.frontend_origin:
    allowed_origins.append(settings.frontend_origin.rstrip("/"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - start) * 1000.0
    logger.info("%s %s -> %s (%.2f ms)", request.method, request.url.path, response.status_code, duration_ms)
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Validation failed",
            "details": [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()],
        },
    )


@app.exception_handler(Exception)
async def generic_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"error": "An internal server error occurred."},
    )


@app.get("/")
def root():
    return {
        "service": settings.app_name,
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health():
    global _predictor
    if _predictor is None:
        try:
            load_predictor()
        except Exception as exc:
            logger.error("Health check failed while loading model: %s", exc)
            _predictor = None

    loaded = _predictor is not None and getattr(_predictor, "pipeline", None) is not None
    model_type = _predictor.model_type if loaded else None
    return HealthResponse(
        status="ok" if loaded else "degraded",
        app_name=settings.app_name,
        model_loaded=loaded,
        model_type=model_type,
        hot_threshold=settings.hot_threshold,
        warm_threshold=settings.warm_threshold,
    )


@app.post("/predict", response_model=PredictionResponse)
def predict_single(enquiry: EnquiryInput):
    predictor = get_predictor()
    return predictor.predict_one(enquiry)


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(payload: BatchEnquiryRequest):
    if len(payload.enquiries) > settings.max_batch_size:
        raise HTTPException(
            status_code=400,
            detail=f"Batch size {len(payload.enquiries)} exceeds maximum allowed limit of {settings.max_batch_size}.",
        )
    predictor = get_predictor()
    predictions = predictor.predict_batch(payload.enquiries)
    return BatchPredictionResponse(total=len(predictions), predictions=predictions)


@app.get("/model/metrics")
def get_model_metrics():
    if not settings.metrics_path.exists():
        raise HTTPException(status_code=404, detail="Evaluation metrics not found. Run train_model.py first.")
    return json.loads(settings.metrics_path.read_text(encoding="utf-8"))


@app.get("/enquiries")
def list_enquiries(limit: int = Query(default=2000, ge=1, le=2000)):
    """Read-only endpoint returning historical synthetic enquiries scored by the active model."""
    global _enquiries_cache
    predictor = get_predictor()

    if _enquiries_cache is None:
        if not settings.dataset_path.exists():
            raise HTTPException(status_code=404, detail="Dataset not found.")
        df = pd.read_csv(settings.dataset_path)
        inputs = [
            EnquiryInput(
                enquiry_id=str(row["enquiry_id"]),
                course=str(row["course"]),
                source=str(row["source"]),
                response_time_hours=float(row["response_time_hours"]),
                number_of_followups=int(row["number_of_followups"]),
                location=str(row["location"]),
            )
            for _, row in df.iterrows()
        ]
        preds = predictor.predict_batch(inputs)
        rows = []
        for idx, (_, row) in enumerate(df.iterrows()):
            pred = preds[idx]
            rows.append(
                {
                    "enquiry_id": str(row["enquiry_id"]),
                    "course": str(row["course"]),
                    "source": str(row["source"]),
                    "response_time_hours": float(row["response_time_hours"]),
                    "number_of_followups": int(row["number_of_followups"]),
                    "location": str(row["location"]),
                    "actual_outcome": int(row["outcome"]),
                    "lead_score": pred.lead_score,
                    "conversion_probability": pred.conversion_probability,
                    "lead_category": pred.lead_category,
                    "next_action": pred.next_action,
                    "reasons": pred.reasons,
                }
            )
        rows.sort(key=lambda r: r["lead_score"], reverse=True)
        _enquiries_cache = rows

    return {"total": len(_enquiries_cache), "enquiries": _enquiries_cache[:limit]}
