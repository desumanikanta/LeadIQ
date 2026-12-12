"""
Mathematically Exact Additive Log-Odds Explainability for LeadIQ.

For the production SplineTransformer + LogisticRegression pipeline:
1. Computes exact per-column log-odds contributions relative to the training
   feature baseline: (x_transformed - baseline) * coef_[0].
2. Aggregates one-hot categoricals, spline basis functions, binary threshold
   indicators, and source×course interactions (split 50/50) back to the 5
   original input features (`course`, `source`, `location`,
   `response_time_hours`, `number_of_followups`).
3. Ranks features by absolute log-odds contribution and returns the top 3
   human-readable reasons.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

from app.services.features import (
    BINARY_NUM_COLS,
    ENG_CAT_COLS,
    SPLINE_NUM_COLS,
)


def _build_reason_sentence(feature: str, contrib: float, raw: dict[str, Any]) -> str:
    positive = contrib >= 0.0
    course = raw.get("course", "")
    source = raw.get("source", "")
    location = raw.get("location", "")
    rt = float(raw.get("response_time_hours", 0.0))
    fu = int(raw.get("number_of_followups", 0))

    if feature == "source":
        if positive:
            return f"{source} source positively influenced the conversion score"
        return f"{source} source lowered conversion probability relative to direct channels"

    if feature == "response_time_hours":
        if positive:
            return f"Fast response time ({rt:.1f} hrs) increased the lead score"
        return f"Delayed response time ({rt:.1f} hrs) reduced conversion probability"

    if feature == "number_of_followups":
        if fu == 0:
            return "Zero follow-ups recorded so far reduced the score"
        if positive:
            return f"Follow-up engagement ({fu} follow-ups) positively influenced the score"
        if fu >= 6:
            return f"Excessive follow-ups ({fu}) without enrollment lowered conversion odds"
        return f"Limited follow-up engagement ({fu} follow-up) reduced the score"

    if feature == "course":
        if positive:
            return f"Course demand ({course}) positively contributed to the score"
        return f"Course selection ({course}) had a modest negative impact on conversion"

    if feature == "location":
        if positive:
            return f"Location ({location}) positively influenced enrollment likelihood"
        return f"Location ({location}) slightly lowered predicted conversion probability"

    direction = "increased" if positive else "reduced"
    return f"{feature} {direction} the predicted conversion score"


def _build_column_mapping(preprocessor: Any) -> list[list[tuple[str, float]]]:
    """Map each transformed feature column to [(original_feature, weight_share), ...]."""
    mapping: list[list[tuple[str, float]]] = []

    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(ENG_CAT_COLS))
    for name in cat_names:
        if name.startswith("source_x_course_"):
            mapping.append([("source", 0.5), ("course", 0.5)])
        elif name.startswith("course_"):
            mapping.append([("course", 1.0)])
        elif name.startswith("source_"):
            mapping.append([("source", 1.0)])
        elif name.startswith("location_"):
            mapping.append([("location", 1.0)])
        else:
            mapping.append([(name, 1.0)])

    spline_tr = preprocessor.named_transformers_["spline"]
    spline_names = list(spline_tr.get_feature_names_out(SPLINE_NUM_COLS))
    for name in spline_names:
        if name.startswith("log_response_time"):
            mapping.append([("response_time_hours", 1.0)])
        elif name.startswith("number_of_followups"):
            mapping.append([("number_of_followups", 1.0)])
        else:
            mapping.append([(name, 1.0)])

    for col in BINARY_NUM_COLS:
        if col == "is_high_intent_source":
            mapping.append([("source", 1.0)])
        elif col.startswith("rt_"):
            mapping.append([("response_time_hours", 1.0)])
        elif col.startswith("fu_"):
            mapping.append([("number_of_followups", 1.0)])
        else:
            mapping.append([(col, 1.0)])

    return mapping


def compute_batch_reasons(
    model_bundle: dict[str, Any],
    features_df: pd.DataFrame,
    raw_enquiries: list[dict[str, Any]],
    top_k: int = 3,
) -> list[tuple[list[str], dict[str, float]]]:
    """Compute top-k additive log-odds reasons and grouped contributions for a batch."""
    if len(raw_enquiries) == 0:
        return []

    pipeline = model_bundle["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    x_transformed = preprocessor.transform(features_df)
    if hasattr(x_transformed, "toarray"):
        x_transformed = x_transformed.toarray()

    baseline = model_bundle["feature_baseline"]
    weights = classifier.coef_[0]
    contribs_matrix = (x_transformed - baseline) * weights
    col_mapping = _build_column_mapping(preprocessor)

    outputs: list[tuple[list[str], dict[str, float]]] = []
    for idx, raw_enquiry in enumerate(raw_enquiries):
        grouped_contribs: dict[str, float] = {
            "course": 0.0,
            "source": 0.0,
            "location": 0.0,
            "response_time_hours": 0.0,
            "number_of_followups": 0.0,
        }
        for targets, val in zip(col_mapping, contribs_matrix[idx]):
            v = float(val)
            for orig_feat, share in targets:
                grouped_contribs[orig_feat] = grouped_contribs.get(orig_feat, 0.0) + v * share

        ranked = sorted(grouped_contribs.items(), key=lambda kv: abs(kv[1]), reverse=True)
        reasons = [_build_reason_sentence(feat, val, raw_enquiry) for feat, val in ranked[:top_k]]
        outputs.append((reasons, {k: round(v, 4) for k, v in ranked}))
    return outputs


def compute_top_reasons(
    model_bundle: dict[str, Any],
    features_df: pd.DataFrame,
    raw_enquiry: dict[str, Any],
    top_k: int = 3,
) -> tuple[list[str], dict[str, float]]:
    """Return top-k human-readable reasons and grouped feature contributions."""
    return compute_batch_reasons(model_bundle, features_df, [raw_enquiry], top_k=top_k)[0]
