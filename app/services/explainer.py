"""
Feature-level explainability for LeadIQ.

Computes mathematically accurate per-enquiry feature contributions:
- Exact coefficient-based log-odds contributions (relative to training mean)
  when the selected model is Logistic Regression.
- SHAP TreeExplainer contributions when the selected model is Random Forest.

Encoded one-hot categorical columns are grouped back into their original
feature names (`course`, `source`, `response_time_hours`, `number_of_followups`,
`location`) before ranking the top 3 reasons.
"""

from __future__ import annotations

from typing import Any
import numpy as np
import pandas as pd

CATEGORICAL_FEATURES = ("course", "source", "location")
NUMERIC_FEATURES = ("response_time_hours", "number_of_followups")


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


def _group_feature_names(preprocessor: Any) -> list[str]:
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(list(CATEGORICAL_FEATURES)))
    grouped: list[str] = []
    for name in cat_names:
        matched = name
        for col in CATEGORICAL_FEATURES:
            if name.startswith(f"{col}_"):
                matched = col
                break
        grouped.append(matched)
    grouped.extend(list(NUMERIC_FEATURES))
    return grouped


def compute_batch_reasons(
    model_bundle: dict[str, Any],
    features_df: pd.DataFrame,
    raw_enquiries: list[dict[str, Any]],
    top_k: int = 3,
) -> list[tuple[list[str], dict[str, float]]]:
    """Compute top-k human-readable reasons and grouped contributions for a batch."""
    if len(raw_enquiries) == 0:
        return []

    pipeline = model_bundle["pipeline"]
    model_type = model_bundle["model_type"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    x_transformed = preprocessor.transform(features_df)
    if hasattr(x_transformed, "toarray"):
        x_transformed = x_transformed.toarray()

    grouped_names = _group_feature_names(preprocessor)

    if model_type == "LogisticRegression":
        baseline = model_bundle["feature_baseline"]
        weights = classifier.coef_[0]
        contribs_matrix = (x_transformed - baseline) * weights
    else:
        import shap

        explainer = model_bundle.get("shap_explainer") or shap.TreeExplainer(classifier)
        shap_vals = explainer.shap_values(x_transformed, check_additivity=False)
        if isinstance(shap_vals, list):
            contribs_matrix = np.asarray(shap_vals[1])
        elif np.ndim(shap_vals) == 3:
            contribs_matrix = np.asarray(shap_vals)[:, :, 1]
        else:
            contribs_matrix = np.asarray(shap_vals)

    outputs: list[tuple[list[str], dict[str, float]]] = []
    for idx, raw_enquiry in enumerate(raw_enquiries):
        grouped_contribs: dict[str, float] = {}
        for feat_name, val in zip(grouped_names, contribs_matrix[idx]):
            grouped_contribs[feat_name] = grouped_contribs.get(feat_name, 0.0) + float(val)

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
