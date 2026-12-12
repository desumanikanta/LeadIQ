"""
LeadIQ Prediction Service.

Loads the serialized SplineLogisticRegression Joblib bundle and exposes single
and batch scoring with configurable lead category thresholds and unseen-category
warnings.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd

from app.config import settings
from app.schemas import (
    ALLOWED_COURSES,
    ALLOWED_LOCATIONS,
    ALLOWED_SOURCES,
    EnquiryInput,
    PredictionResponse,
)
from app.services.explainer import compute_batch_reasons
from app.services.features import RAW_FEATURE_COLUMNS, engineer_features


class LeadPredictor:
    def __init__(self, model_bundle: dict[str, Any]):
        self.bundle = model_bundle
        self.pipeline = model_bundle["pipeline"]
        self.model_type = model_bundle["model_type"]

    @classmethod
    def from_file(cls, path: Path) -> "LeadPredictor":
        bundle = joblib.load(path)
        return cls(bundle)

    @staticmethod
    def categorize_score(score: int) -> tuple[str, str]:
        if score >= settings.hot_threshold:
            return "Hot", "Call today"
        if score >= settings.warm_threshold:
            return "Warm", "Send fee details"
        return "Cold", "Follow up in 3 days"

    def predict_one(self, enquiry: EnquiryInput) -> PredictionResponse:
        return self.predict_batch([enquiry])[0]

    def predict_batch(self, enquiries: list[EnquiryInput]) -> list[PredictionResponse]:
        if not enquiries:
            return []

        rows = [
            {
                "course": item.course,
                "source": item.source,
                "location": item.location,
                "response_time_hours": float(item.response_time_hours),
                "number_of_followups": int(item.number_of_followups),
            }
            for item in enquiries
        ]
        df_raw = pd.DataFrame(rows, columns=RAW_FEATURE_COLUMNS)
        df_eng = engineer_features(df_raw)

        probs = np.clip(self.pipeline.predict_proba(df_eng)[:, 1], 0.0, 1.0)
        explanations = compute_batch_reasons(self.bundle, df_eng, rows, top_k=3)

        results: list[PredictionResponse] = []
        for idx, item in enumerate(enquiries):
            warnings: list[str] = []
            if item.course not in ALLOWED_COURSES:
                warnings.append(f"Unseen course '{item.course}' handled via fallback encoding.")
            if item.source not in ALLOWED_SOURCES:
                warnings.append(f"Unseen source '{item.source}' handled via fallback encoding.")
            if item.location not in ALLOWED_LOCATIONS:
                warnings.append(f"Unseen location '{item.location}' handled via fallback encoding.")

            prob = float(probs[idx])
            score = int(np.clip(round(prob * 100), 0, 100))
            category, next_action = self.categorize_score(score)
            reasons, _ = explanations[idx]

            results.append(
                PredictionResponse(
                    enquiry_id=item.enquiry_id,
                    lead_score=score,
                    conversion_probability=round(prob, 4),
                    lead_category=category,
                    reasons=reasons,
                    next_action=next_action,
                    warnings=warnings,
                )
            )
        return results
