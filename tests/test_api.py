"""API integration tests for LeadIQ FastAPI endpoints."""

from __future__ import annotations

import asyncio
import httpx
from app.main import app, load_predictor

load_predictor()


async def _request(method: str, path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.request(method, path, **kwargs)


def test_root_and_health():
    root = asyncio.run(_request("GET", "/"))
    assert root.status_code == 200
    assert root.json()["service"] == "LeadIQ"

    health = asyncio.run(_request("GET", "/health"))
    assert health.status_code == 200
    body = health.json()
    assert body["model_loaded"] is True
    assert body["status"] == "ok"


def test_predict_single_endpoint():
    payload = {
        "enquiry_id": "ENQ-9999",
        "course": "AI/ML",
        "source": "Referral",
        "response_time_hours": 1.5,
        "number_of_followups": 3,
        "location": "Hyderabad",
    }
    resp = asyncio.run(_request("POST", "/predict", json=payload))
    assert resp.status_code == 200
    data = resp.json()
    assert data["enquiry_id"] == "ENQ-9999"
    assert 0 <= data["lead_score"] <= 100
    assert 0.0 <= data["conversion_probability"] <= 1.0
    assert data["lead_category"] in ("Hot", "Warm", "Cold")
    assert len(data["reasons"]) == 3
    assert data["next_action"] in ("Call today", "Send fee details", "Follow up in 3 days")
    assert data["warnings"] == []


def test_predict_batch_and_metrics_endpoints():
    payload = {
        "enquiries": [
            {
                "enquiry_id": "B-1",
                "course": "Python",
                "source": "Walk-in",
                "response_time_hours": 0.5,
                "number_of_followups": 2,
                "location": "Bengaluru",
            },
            {
                "enquiry_id": "B-2",
                "course": "Digital Marketing",
                "source": "Instagram",
                "response_time_hours": 36.0,
                "number_of_followups": 0,
                "location": "Other",
            },
        ]
    }
    resp = asyncio.run(_request("POST", "/predict/batch", json=payload))
    assert resp.status_code == 200
    body = resp.json()
    assert body["total"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["lead_score"] > body["predictions"][1]["lead_score"]

    metrics_resp = asyncio.run(_request("GET", "/model/metrics"))
    assert metrics_resp.status_code == 200
    m = metrics_resp.json()
    assert "selected_model" in m
    assert "holdout_test_results" in m

    enq_resp = asyncio.run(_request("GET", "/enquiries?limit=25"))
    assert enq_resp.status_code == 200
    enq_body = enq_resp.json()
    assert enq_body["total"] == 2000
    assert len(enq_body["enquiries"]) == 25
    scores = [e["lead_score"] for e in enq_body["enquiries"]]
    assert scores == sorted(scores, reverse=True)
