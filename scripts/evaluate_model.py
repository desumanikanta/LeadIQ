"""
Independent Evaluation, Latency, and Cost Analysis script for LeadIQ.

Evaluates the saved Joblib model on the 30-case independent evaluation set
(data/evaluation_cases.csv), benchmarks single-request latency & throughput,
and writes the consolidated reports/metrics.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from app.config import settings
from app.schemas import EnquiryInput
from app.services.predictor import LeadPredictor

EVAL_PATH = Path("data/evaluation_cases.csv")
TRAIN_METRICS_PATH = Path("reports/training_metrics.json")
METRICS_OUT_PATH = Path("reports/metrics.json")


def main() -> None:
    if not settings.model_path.exists():
        raise FileNotFoundError(f"Model not found at {settings.model_path}. Run scripts/train_model.py first.")
    if not EVAL_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found at {EVAL_PATH}.")

    predictor = LeadPredictor.from_file(settings.model_path)
    eval_df = pd.read_csv(EVAL_PATH)

    y_true = []
    y_prob = []
    y_pred = []
    case_results = []
    latencies_ms = []

    for _, row in eval_df.iterrows():
        req = EnquiryInput(
            enquiry_id=str(row["case_id"]),
            course=str(row["course"]),
            source=str(row["source"]),
            response_time_hours=float(row["response_time_hours"]),
            number_of_followups=int(row["number_of_followups"]),
            location=str(row["location"]),
        )
        t0 = time.perf_counter()
        res = predictor.predict_one(req)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        pred_label = 1 if res.conversion_probability >= 0.5 else 0
        y_true.append(int(row["expected_outcome"]))
        y_prob.append(res.conversion_probability)
        y_pred.append(pred_label)

        case_results.append(
            {
                "case_id": req.enquiry_id,
                "expected_outcome": int(row["expected_outcome"]),
                "predicted_outcome": pred_label,
                "lead_score": res.lead_score,
                "lead_category": res.lead_category,
                "next_action": res.next_action,
                "reasons": res.reasons,
                "warnings": res.warnings,
            }
        )

    # Repeat benchmark 100 times for stable latency/throughput measurement
    sample_req = EnquiryInput(
        course="AI/ML",
        source="Referral",
        response_time_hours=1.5,
        number_of_followups=3,
        location="Hyderabad",
    )
    t_start = time.perf_counter()
    for _ in range(100):
        predictor.predict_one(sample_req)
    total_100_sec = time.perf_counter() - t_start
    avg_latency_ms = (total_100_sec / 100.0) * 1000.0
    throughput_rps = 100.0 / total_100_sec if total_100_sec > 0 else 0.0

    # Transparent infrastructure cost estimate (e.g., $7/month Render Starter = ~$0.0000027/sec)
    monthly_hosting_usd = 7.0
    seconds_per_month = 30 * 24 * 3600
    infra_cost_per_100 = (monthly_hosting_usd / seconds_per_month) * total_100_sec

    train_metrics = {}
    if TRAIN_METRICS_PATH.exists():
        train_metrics = json.loads(TRAIN_METRICS_PATH.read_text(encoding="utf-8"))

    eval_metrics = {
        "count": int(len(eval_df)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }

    consolidated = {
        **train_metrics,
        "independent_evaluation": {
            "metrics": eval_metrics,
            "cases": case_results,
        },
        "performance_and_cost": {
            "external_llm_api_cost_per_100_requests_usd": 0.0,
            "avg_prediction_latency_ms": round(avg_latency_ms, 3),
            "approx_throughput_req_per_sec": round(throughput_rps, 1),
            "estimated_infra_cost_per_100_requests_usd": round(infra_cost_per_100, 8),
            "infra_assumption": "Single-instance CPU hosting at $7/month ($0.0000027/sec) running sequentially",
        },
    }

    METRICS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT_PATH.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    print("=== Independent 30-Case Evaluation ===")
    print(f"Acc: {eval_metrics['accuracy']:.4f} | Prec: {eval_metrics['precision']:.4f} | Rec: {eval_metrics['recall']:.4f} | F1: {eval_metrics['f1_score']:.4f} | AUC: {eval_metrics['roc_auc']:.4f}")
    print(f"Avg Latency: {avg_latency_ms:.3f} ms | Throughput: {throughput_rps:.1f} req/sec | External LLM Cost/100 reqs: $0.00")


if __name__ == "__main__":
    main()
