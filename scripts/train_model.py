"""
Production Training Pipeline for LeadIQ (SplineLogisticRegression).

1. Loads data/student_enquiries.csv (2,000 synthetic rows).
2. Performs stratified 80/20 train-test split (random_state=42).
3. Runs 5-fold Stratified CV on the 1,600-row training split.
4. Fits the validated SplineTransformer + LogisticRegression(C=0.05) pipeline
   on X_train and saves models/lead_scoring_model.joblib.
5. Saves confusion matrix and calibration curve figures to reports/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from app.services.features import (
    RAW_FEATURE_COLUMNS,
    build_spline_logistic_pipeline,
    engineer_features,
)

DATA_PATH = Path("data/student_enquiries.csv")
MODEL_PATH = Path("models/lead_scoring_model.joblib")
FIGURES_DIR = Path("reports/figures")
TRAIN_METRICS_PATH = Path("reports/training_metrics.json")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "support": int(len(y_true)),
    }


def save_diagnostic_plots(y_test: np.ndarray, y_prob: np.ndarray, model_name: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_test, (y_prob >= 0.5).astype(int))

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Not Joined (0)", "Joined (1)"])
    ax.set_yticklabels(["Not Joined (0)", "Joined (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({model_name})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8, strategy="uniform")
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    ax.plot(prob_pred, prob_true, "s-", color="#6D28D9", label=model_name)
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Fraction of Joined")
    ax.set_title(f"Probability Calibration Curve ({model_name})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}.")

    df = pd.read_csv(DATA_PATH)
    X_raw = df[RAW_FEATURE_COLUMNS]
    y = df["outcome"].values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train_eng = engineer_features(X_train_raw)
    X_test_eng = engineer_features(X_test_raw)

    pipeline = build_spline_logistic_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_res = cross_validate(pipeline, X_train_eng, y_train, cv=cv, scoring=scoring)
    cv_summary = {
        metric: round(float(np.mean(cv_res[f"test_{metric}"])), 4) for metric in scoring
    }

    pipeline.fit(X_train_eng, y_train)
    holdout_probs = pipeline.predict_proba(X_test_eng)[:, 1]
    holdout_metrics = compute_metrics(y_test, holdout_probs)
    save_diagnostic_plots(y_test, holdout_probs, "SplineLogisticRegression")

    X_train_trans = pipeline.named_steps["preprocessor"].transform(X_train_eng)
    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()

    bundle = {
        "pipeline": pipeline,
        "model_type": "SplineLogisticRegression",
        "feature_baseline": np.mean(X_train_trans, axis=0),
        "feature_columns": RAW_FEATURE_COLUMNS,
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    payload = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train_eng)),
        "test_rows": int(len(X_test_eng)),
        "selected_model": "SplineLogisticRegression",
        "selection_criterion": "5-fold Stratified CV ROC-AUC, Calibration (Brier), Latency & Zero Extra Dependencies",
        "cv_results": {"SplineLogisticRegression": cv_summary},
        "holdout_test_results": {"SplineLogisticRegression": holdout_metrics},
    }
    TRAIN_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== Production SplineLogisticRegression ===")
    print(f"5-Fold Training CV -> AUC: {cv_summary['roc_auc']:.4f} | Acc: {cv_summary['accuracy']:.4f} | F1: {cv_summary['f1']:.4f}")
    print(f"Holdout (400 rows) -> Acc: {holdout_metrics['accuracy']:.4f} | Prec: {holdout_metrics['precision']:.4f} | Rec: {holdout_metrics['recall']:.4f} | F1: {holdout_metrics['f1_score']:.4f} | AUC: {holdout_metrics['roc_auc']:.4f} | Brier: {holdout_metrics['brier_score']:.4f}")
    print(f"Saved serialized production model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
