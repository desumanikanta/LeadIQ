"""
Shared feature engineering and Spline + LogisticRegression pipeline builder.

Used identically by both training (scripts/train_model.py) and production
inference (app/services/predictor.py) to prevent any train-serving skew.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

RAW_FEATURE_COLUMNS = [
    "course",
    "source",
    "location",
    "response_time_hours",
    "number_of_followups",
]

ENG_CAT_COLS = ["course", "source", "location", "source_x_course"]
SPLINE_NUM_COLS = ["log_response_time", "number_of_followups"]
BINARY_NUM_COLS = [
    "is_high_intent_source",
    "rt_le_1h",
    "rt_1_4h",
    "rt_4_12h",
    "rt_gt_12h",
    "fu_zero",
    "fu_sweet_spot",
    "fu_excessive",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute prediction-time domain & interaction features without leakage."""
    out = df[RAW_FEATURE_COLUMNS].copy()
    rt = pd.to_numeric(out["response_time_hours"], errors="coerce").fillna(0.0).clip(lower=0.0)
    fu = pd.to_numeric(out["number_of_followups"], errors="coerce").fillna(0).astype(int).clip(lower=0)

    out["response_time_hours"] = rt
    out["number_of_followups"] = fu
    out["log_response_time"] = np.log1p(rt)

    out["rt_le_1h"] = (rt <= 1.0).astype(int)
    out["rt_1_4h"] = ((rt > 1.0) & (rt <= 4.0)).astype(int)
    out["rt_4_12h"] = ((rt > 4.0) & (rt <= 12.0)).astype(int)
    out["rt_gt_12h"] = (rt > 12.0).astype(int)

    out["fu_zero"] = (fu == 0).astype(int)
    out["fu_sweet_spot"] = ((fu >= 2) & (fu <= 4)).astype(int)
    out["fu_excessive"] = (fu >= 6).astype(int)

    out["is_high_intent_source"] = out["source"].isin(["Walk-in", "Referral"]).astype(int)
    out["source_x_course"] = out["source"].astype(str) + "__" + out["course"].astype(str)
    return out


def build_spline_logistic_pipeline() -> Pipeline:
    """Build the validated SplineTransformer + LogisticRegression(C=0.05) pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ENG_CAT_COLS),
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False), SPLINE_NUM_COLS),
            ("bin", StandardScaler(), BINARY_NUM_COLS),
        ]
    )
    clf = LogisticRegression(C=0.05, max_iter=1500, random_state=42)
    return Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
