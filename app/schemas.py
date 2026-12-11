"""Pydantic request and response schemas for LeadIQ API."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field, field_validator

ALLOWED_COURSES = (
    "Python",
    "Java",
    "AI/ML",
    "Data Science",
    "Full Stack Development",
    "Digital Marketing",
)

ALLOWED_SOURCES = (
    "Instagram",
    "Google Ads",
    "Referral",
    "Walk-in",
    "Website",
    "Facebook",
)

ALLOWED_LOCATIONS = (
    "Hyderabad",
    "Bengaluru",
    "Chennai",
    "Vijayawada",
    "Pune",
    "Other",
)


class EnquiryInput(BaseModel):
    enquiry_id: str | None = Field(default=None, max_length=32, description="Optional enquiry identifier")
    course: str = Field(..., min_length=1, max_length=80, examples=["AI/ML"])
    source: str = Field(..., min_length=1, max_length=60, examples=["Referral"])
    response_time_hours: float = Field(
        ...,
        ge=0.0,
        le=720.0,
        description="Hours between student enquiry and first counselor response (0 to 720)",
        examples=[1.5],
    )
    number_of_followups: int = Field(
        ...,
        ge=0,
        le=50,
        description="Number of follow-up interactions completed (0 to 50)",
        examples=[3],
    )
    location: str = Field(..., min_length=1, max_length=60, examples=["Hyderabad"])

    @field_validator("course", "source", "location")
    @classmethod
    def strip_non_empty(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Field cannot be blank or whitespace-only.")
        return cleaned


class PredictionResponse(BaseModel):
    enquiry_id: str | None = None
    lead_score: int = Field(..., ge=0, le=100)
    conversion_probability: float = Field(..., ge=0.0, le=1.0)
    lead_category: Literal["Hot", "Warm", "Cold"]
    reasons: list[str] = Field(..., min_length=3, max_length=3)
    next_action: Literal["Call today", "Send fee details", "Follow up in 3 days"]
    warnings: list[str] = Field(default_factory=list)


class BatchEnquiryRequest(BaseModel):
    enquiries: list[EnquiryInput] = Field(..., min_length=1)


class BatchPredictionResponse(BaseModel):
    total: int
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    app_name: str
    model_loaded: bool
    model_type: str | None = None
    hot_threshold: int
    warm_threshold: int
