"""
ML Training Pipeline for LeadIQ.

1. Loads data/student_enquiries.csv.
2. Performs stratified 80/20 train-test split (test set kept strictly independent).
3. Compares Logistic Regression and Random Forest using 5-fold Stratified CV
   on the training split only.
4. Selects the best model by CV ROC-AUC.
5. Evaluates on the independent 20% test set (Accuracy, Precision, Recall, F1,
   ROC-AUC, Confusion Matrix, Brier Score & Calibration Curve).
6. Saves the trained bundle (pipeline + explainer metadata) via Joblib.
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_PATH = Path("data/student_enquiries.csv")
MODEL_PATH = Path("models/lead_scoring_model.joblib")
FIGURES_DIR = Path("reports/figures")
TRAIN_METRICS_PATH = Path("reports/training_metrics.json")

CATEGORICAL_COLS = ["course", "source", "location"]
NUMERIC_COLS = ["response_time_hours", "number_of_followups"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERIC_COLS


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred).tolist()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "confusion_matrix": cm,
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
    ax.plot(prob_pred, prob_true, "s-", color="#1d4ed8", label=model_name)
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
    X = df[FEATURE_COLS]
    y = df["outcome"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    candidates = {
        "LogisticRegression": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                ("classifier", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=8,
                        min_samples_leaf=8,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    cv_summary = {}

    for name, pipe in candidates.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        cv_summary[name] = {
            metric: round(float(np.mean(res[f"test_{metric}"])), 4) for metric in scoring
        }

    # Select best model strictly from training CV ROC-AUC (no test set leakage)
    best_name = max(cv_summary, key=lambda k: cv_summary[k]["roc_auc"])
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    # Also fit the runner-up on X_train solely for transparent test comparison reporting
    test_comparison = {}
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        test_comparison[name] = compute_metrics(y_test, probs)

    best_probs = best_pipeline.predict_proba(X_test)[:, 1]
    save_diagnostic_plots(y_test, best_probs, best_name)

    X_train_trans = best_pipeline.named_steps["preprocessor"].transform(X_train)
    if hasattr(X_train_trans, "toarray"):
        X_train_trans = X_train_trans.toarray()

    bundle = {
        "pipeline": best_pipeline,
        "model_type": best_name,
        "feature_baseline": np.mean(X_train_trans, axis=0),
        "feature_columns": FEATURE_COLS,
    }
    if best_name == "RandomForest":
        import shap

        bundle["shap_explainer"] = shap.TreeExplainer(best_pipeline.named_steps["classifier"])

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL_PATH)

    payload = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "selected_model": best_name,
        "selection_criterion": "5-fold Stratified CV ROC-AUC on training split",
        "cv_results": cv_summary,
        "holdout_test_results": test_comparison,
    }
    TRAIN_METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAIN_METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=== 5-Fold Training CV Results ===")
    for name, m in cv_summary.items():
        print(f"{name:20s} -> AUC: {m['roc_auc']:.4f} | F1: {m['f1']:.4f} | Acc: {m['accuracy']:.4f}")
    print(f"\nSelected Model: {best_name}")
    print("=== Independent Holdout Test Set (400 rows) ===")
    for name, m in test_comparison.items():
        print(f"{name:20s} -> Acc: {m['accuracy']:.4f} | Prec: {m['precision']:.4f} | Rec: {m['recall']:.4f} | F1: {m['f1_score']:.4f} | AUC: {m['roc_auc']:.4f} | Brier: {m['brier_score']:.4f}")
    print(f"\nSaved model -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
