"""Validation and edge-case tests for LeadIQ API."""

from __future__ import annotations

import asyncio
import httpx
from app.config import settings
from app.main import app, load_predictor

load_predictor()


async def _post(path: str, payload: dict) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(path, json=payload)


def test_missing_fields_rejected():
    resp = asyncio.run(_post("/predict", {"course": "AI/ML"}))
    assert resp.status_code == 422


def test_invalid_data_types_rejected():
    resp = asyncio.run(
        _post(
            "/predict",
            {
                "course": "AI/ML",
                "source": "Referral",
                "response_time_hours": "not_a_number",
                "number_of_followups": 2,
                "location": "Hyderabad",
            },
        )
    )
    assert resp.status_code == 422


def test_negative_values_rejected():
    resp_rt = asyncio.run(
        _post(
            "/predict",
            {
                "course": "AI/ML",
                "source": "Referral",
                "response_time_hours": -1.0,
                "number_of_followups": 2,
                "location": "Hyderabad",
            },
        )
    )
    assert resp_rt.status_code == 422

    resp_fu = asyncio.run(
        _post(
            "/predict",
            {
                "course": "AI/ML",
                "source": "Referral",
                "response_time_hours": 1.0,
                "number_of_followups": -3,
                "location": "Hyderabad",
            },
        )
    )
    assert resp_fu.status_code == 422


def test_unseen_categorical_values_handled_with_warning():
    resp = asyncio.run(
        _post(
            "/predict",
            {
                "course": "Rust Systems",
                "source": "LinkedIn",
                "response_time_hours": 2.0,
                "number_of_followups": 2,
                "location": "Kochi",
            },
        )
    )
    assert resp.status_code == 200
    data = resp.json()
    assert 0 <= data["lead_score"] <= 100
    assert len(data["warnings"]) == 3


def test_empty_and_oversized_batch_rejected():
    empty_resp = asyncio.run(_post("/predict/batch", {"enquiries": []}))
    assert empty_resp.status_code == 422

    single = {
        "course": "Python",
        "source": "Referral",
        "response_time_hours": 1.0,
        "number_of_followups": 2,
        "location": "Hyderabad",
    }
    oversized = {"enquiries": [single] * (settings.max_batch_size + 1)}
    over_resp = asyncio.run(_post("/predict/batch", oversized))
    assert over_resp.status_code == 400


def test_whitespace_only_string_rejected():
    resp = asyncio.run(
        _post(
            "/predict",
            {
                "course": "   ",
                "source": "Referral",
                "response_time_hours": 1.0,
                "number_of_followups": 2,
                "location": "Hyderabad",
            },
        )
    )
    assert resp.status_code == 422
