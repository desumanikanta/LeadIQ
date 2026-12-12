"""Unit tests for dataset generation, preprocessing, model scoring, and explainability."""

from __future__ import annotations

import numpy as np
import pandas as pd
from app.config import settings
from app.schemas import EnquiryInput
from app.services.explainer import compute_top_reasons
from app.services.features import RAW_FEATURE_COLUMNS, engineer_features
from app.services.predictor import LeadPredictor
from scripts.generate_dataset import generate_student_enquiries


def test_dataset_generation_contract():
    df = generate_student_enquiries(n_rows=2000, seed=42)
    assert len(df) == 2000
    assert list(df.columns) == [
        "enquiry_id",
        "course",
        "source",
        "response_time_hours",
        "number_of_followups",
        "location",
        "outcome",
    ]
    assert df.isna().sum().sum() == 0
    assert df["enquiry_id"].is_unique
    conv_rate = df["outcome"].mean()
    assert 0.25 <= conv_rate <= 0.70


def test_lead_category_boundaries():
    assert LeadPredictor.categorize_score(80) == ("Hot", "Call today")
    assert LeadPredictor.categorize_score(100) == ("Hot", "Call today")
    assert LeadPredictor.categorize_score(79) == ("Warm", "Send fee details")
    assert LeadPredictor.categorize_score(50) == ("Warm", "Send fee details")
    assert LeadPredictor.categorize_score(49) == ("Cold", "Follow up in 3 days")
    assert LeadPredictor.categorize_score(0) == ("Cold", "Follow up in 3 days")


def test_model_predictions_and_explanations():
    predictor = LeadPredictor.from_file(settings.model_path)

    hot_enquiry = EnquiryInput(
        enquiry_id="TEST-HOT",
        course="AI/ML",
        source="Referral",
        response_time_hours=0.5,
        number_of_followups=3,
        location="Hyderabad",
    )
    cold_enquiry = EnquiryInput(
        enquiry_id="TEST-COLD",
        course="Digital Marketing",
        source="Instagram",
        response_time_hours=48.0,
        number_of_followups=0,
        location="Other",
    )

    hot_res = predictor.predict_one(hot_enquiry)
    cold_res = predictor.predict_one(cold_enquiry)

    assert 0 <= hot_res.lead_score <= 100
    assert 0 <= cold_res.lead_score <= 100
    assert hot_res.lead_score > cold_res.lead_score + 25
    assert len(hot_res.reasons) == 3
    assert len(cold_res.reasons) == 3
    assert all(isinstance(r, str) and len(r) > 10 for r in hot_res.reasons)


def test_independent_evaluation_cases_accuracy():
    predictor = LeadPredictor.from_file(settings.model_path)
    eval_df = pd.read_csv("data/evaluation_cases.csv")
    assert len(eval_df) >= 20

    correct = 0
    for _, row in eval_df.iterrows():
        req = EnquiryInput(
            enquiry_id=str(row["case_id"]),
            course=str(row["course"]),
            source=str(row["source"]),
            response_time_hours=float(row["response_time_hours"]),
            number_of_followups=int(row["number_of_followups"]),
            location=str(row["location"]),
        )
        res = predictor.predict_one(req)
        pred_label = 1 if res.conversion_probability >= 0.5 else 0
        if pred_label == int(row["expected_outcome"]):
            correct += 1

    acc = correct / len(eval_df)
    assert acc >= 0.80, f"Expected >= 80% accuracy on evaluation_cases.csv, got {acc:.2%}"


def test_spline_preprocessing_and_additive_log_odds_exactness():
    predictor = LeadPredictor.from_file(settings.model_path)
    assert predictor.model_type == "SplineLogisticRegression"

    raw_row = {
        "course": "AI/ML",
        "source": "Referral",
        "location": "Hyderabad",
        "response_time_hours": 1.5,
        "number_of_followups": 3,
    }
    df_eng = engineer_features(pd.DataFrame([raw_row], columns=RAW_FEATURE_COLUMNS))
    assert "log_response_time" in df_eng.columns
    assert df_eng["source_x_course"].iloc[0] == "Referral__AI/ML"
    assert df_eng["fu_sweet_spot"].iloc[0] == 1

    reasons, grouped = compute_top_reasons(predictor.bundle, df_eng, raw_row, top_k=3)
    assert len(reasons) == 3
    assert set(grouped.keys()) == {"course", "source", "location", "response_time_hours", "number_of_followups"}

    # Mathematical exactness check: sum of grouped log-odds contributions equals (logit(p) - baseline_logit)
    pipe = predictor.pipeline
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]
    x_trans = pre.transform(df_eng)
    baseline = predictor.bundle["feature_baseline"]

    expected_delta_logit = float(np.dot(x_trans[0] - baseline, clf.coef_[0]))
    assert abs(sum(grouped.values()) - expected_delta_logit) < 1e-3
