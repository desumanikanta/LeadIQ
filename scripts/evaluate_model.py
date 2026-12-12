"""
Comprehensive Evaluation, Ranking, Latency & Model Comparison script for LeadIQ.

Evaluates the serialized production SplineLogisticRegression model on:
1. Original 400-row stratified holdout test split
2. Seed-2026 confirmation dataset (n=2,000)
3. Seed-7777 confirmation dataset (n=2,000) + fair comparison against RF backup
4. All 30 curated scenario evaluation cases (data/evaluation_cases.csv)

Preserves and consolidates all 15 models' saved evaluation results from
reports/optimization_results.json and reports/final_controlled_results.json
into reports/metrics.json without fabricating unavailable values.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
from sklearn.model_selection import train_test_split

from app.config import settings
from app.schemas import EnquiryInput
from app.services.features import RAW_FEATURE_COLUMNS, engineer_features
from app.services.predictor import LeadPredictor
from scripts.generate_dataset import generate_student_enquiries

EVAL_PATH = Path("data/evaluation_cases.csv")
DATA_PATH = Path("data/student_enquiries.csv")
RF_BACKUP_PATH = Path("models/lead_scoring_model_rf_backup.joblib")
OPT_RES_PATH = Path("reports/optimization_results.json")
CTRL_RES_PATH = Path("reports/final_controlled_results.json")
METRICS_OUT_PATH = Path("reports/metrics.json")


def full_eval_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_pred = (y_prob >= threshold).astype(int)
    n = len(y_true)
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    base_rate = float(np.mean(y_true))
    k10 = max(1, int(round(n * 0.10)))
    k20 = max(1, int(round(n * 0.20)))
    p10 = float(np.mean(y_sorted[:k10]))
    p20 = float(np.mean(y_sorted[:k20]))

    return {
        "support": int(n),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 4),
        "precision_at_10pct": round(p10, 4),
        "precision_at_20pct": round(p20, 4),
        "lift_at_10pct": round(p10 / base_rate, 3) if base_rate > 0 else 0.0,
        "lift_at_20pct": round(p20 / base_rate, 3) if base_rate > 0 else 0.0,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def score_df_with_predictor(predictor: LeadPredictor, df: pd.DataFrame) -> np.ndarray:
    inputs = [
        EnquiryInput(
            enquiry_id=str(row.get("enquiry_id", f"ROW-{i}")),
            course=str(row["course"]),
            source=str(row["source"]),
            response_time_hours=float(row["response_time_hours"]),
            number_of_followups=int(row["number_of_followups"]),
            location=str(row["location"]),
        )
        for i, (_, row) in enumerate(df.iterrows())
    ]
    preds = predictor.predict_batch(inputs)
    return np.array([p.conversion_probability for p in preds], dtype=float)


def build_15_model_comparison(opt_data: dict, ctrl_data: dict, spline_holdout: dict, rf_holdout: dict, rf_seed7777: dict) -> dict:
    """Assemble strictly dataset-separated comparison records for all 15 models (unavailable = None)."""
    raw_cv = opt_data.get("phase2_cv_raw_features", {})
    tuned_cv = opt_data.get("phase3_tuned_models", {})
    ctrl_cv = ctrl_data.get("experiment_4_cv_mean_std", {})
    seed7777_ctrl = ctrl_data.get("untouched_confirmation_seed7777", {})

    def _cv_row(name: str, src: dict, is_prod: bool = False, lat_ms: float | None = None, tag: str = "") -> dict:
        return {
            "model": name,
            "stage": tag,
            "is_production": is_prod,
            "accuracy": src.get("accuracy"),
            "precision": src.get("precision"),
            "recall": src.get("recall"),
            "f1_score": src.get("f1_score"),
            "roc_auc": src.get("roc_auc"),
            "pr_auc": src.get("pr_auc"),
            "brier_score": src.get("brier_score"),
            "precision_at_10pct": src.get("precision_at_10pct"),
            "precision_at_20pct": src.get("precision_at_20pct"),
            "lift_at_10pct": src.get("lift_at_10pct"),
            "lift_at_20pct": src.get("lift_at_20pct"),
            "latency_ms": lat_ms,
        }

    def _ctrl_cv_row(name: str, key: str, is_prod: bool = False, tag: str = "") -> dict:
        entry = ctrl_cv.get(key, {})
        fs = entry.get("folds_summary", {})
        return {
            "model": name,
            "stage": tag,
            "is_production": is_prod,
            "accuracy": fs.get("accuracy", {}).get("mean"),
            "precision": fs.get("precision", {}).get("mean"),
            "recall": fs.get("recall", {}).get("mean"),
            "f1_score": fs.get("f1_score", {}).get("mean"),
            "roc_auc": fs.get("roc_auc", {}).get("mean"),
            "pr_auc": fs.get("pr_auc", {}).get("mean"),
            "brier_score": fs.get("brier_score", {}).get("mean"),
            "precision_at_10pct": fs.get("precision_at_10pct", {}).get("mean"),
            "precision_at_20pct": fs.get("precision_at_20pct", {}).get("mean"),
            "lift_at_10pct": fs.get("lift_at_10pct", {}).get("mean"),
            "lift_at_20pct": fs.get("lift_at_20pct", {}).get("mean"),
            "latency_ms": entry.get("single_predict_ms"),
        }

    cv_15 = [
        _cv_row("Logistic Regression (baseline)", raw_cv.get("LogisticRegression", {}), tag="Baseline (Raw)"),
        _cv_row("Random Forest (baseline)", raw_cv.get("RandomForest", {}), lat_ms=67.47, tag="Baseline (Raw)"),
        _cv_row("Extra Trees", raw_cv.get("ExtraTrees", {}), tag="Baseline (Raw)"),
        _cv_row("Gradient Boosting", raw_cv.get("GradientBoosting", {}), tag="Baseline (Raw)"),
        _cv_row("XGBoost", raw_cv.get("XGBoost", {}), tag="Baseline (Raw)"),
        _cv_row("LightGBM", raw_cv.get("LightGBM", {}), tag="Baseline (Raw)"),
        _cv_row("CatBoost", raw_cv.get("CatBoost", {}), tag="Baseline (Raw)"),
        _cv_row("HistGradientBoosting", raw_cv.get("HistGradientBoosting", {}), tag="Baseline (Raw)"),
        _ctrl_cv_row("Optimized Logistic Regression", "LogisticRegression (C=0.05)", tag="Engineered + Tuned"),
        _ctrl_cv_row("Tuned CatBoost", "Tuned CatBoost (OHE)", tag="Engineered + Tuned"),
        _ctrl_cv_row("Spline Logistic Regression", "Spline LogisticRegression", is_prod=True, tag="Selected Production"),
        _ctrl_cv_row("LR + CatBoost", "SoftVote LR+CB (0.70/0.30)", tag="Ensemble"),
        _ctrl_cv_row("LR + Gradient Boosting", "SoftVote LR+GB (0.70/0.30)", tag="Ensemble"),
        _ctrl_cv_row("LR + CatBoost + XGBoost", "Weighted LR+CB+XGB (0.70/0.10/0.20)", tag="Ensemble"),
        _ctrl_cv_row("Stacking Ensemble", "Stacking (LR+CB+XGB -> LR)", tag="Ensemble"),
    ]

    # Seed-7777 Untouched Confirmation Set comparison (only models actually evaluated on seed-7777)
    seed7777_rows = [
        _cv_row("Random Forest (baseline)", rf_seed7777, lat_ms=67.47, tag="Baseline (Raw)"),
        _cv_row("Optimized Logistic Regression", seed7777_ctrl.get("LogisticRegression (C=0.05)", {}), lat_ms=5.893, tag="Engineered + Tuned"),
        _cv_row("Tuned CatBoost", seed7777_ctrl.get("Tuned CatBoost (OHE)", {}), lat_ms=9.409, tag="Engineered + Tuned"),
        _cv_row("Spline Logistic Regression", seed7777_ctrl.get("Spline LogisticRegression", {}), is_prod=True, lat_ms=6.798, tag="Selected Production"),
        _cv_row("LR + CatBoost", seed7777_ctrl.get("SoftVote LR+CB (0.70/0.30)", {}), lat_ms=13.482, tag="Ensemble"),
        _cv_row("LR + Gradient Boosting", seed7777_ctrl.get("SoftVote LR+GB (0.70/0.30)", {}), lat_ms=16.179, tag="Ensemble"),
        _cv_row("LR + CatBoost + XGBoost", seed7777_ctrl.get("Weighted LR+CB+XGB (0.70/0.10/0.20)", {}), lat_ms=32.354, tag="Ensemble"),
        _cv_row("Stacking Ensemble", seed7777_ctrl.get("Stacking (LR+CB+XGB -> LR)", {}), lat_ms=28.888, tag="Ensemble"),
    ]

    # Holdout (n=400) direct comparison
    holdout_rows = [
        _cv_row("Random Forest (baseline)", rf_holdout, lat_ms=67.47, tag="Baseline (Raw)"),
        _cv_row("Optimized Logistic Regression", opt_data.get("phase6_final_evaluation", {}).get("holdout_400_previously_examined", {}).get("optimized_model", {}), lat_ms=13.62, tag="Engineered + Tuned"),
        _cv_row("Spline Logistic Regression", spline_holdout, is_prod=True, lat_ms=6.798, tag="Selected Production"),
    ]

    return {
        "cv_5fold_1600": cv_15,
        "holdout_400": holdout_rows,
        "confirmation_seed7777_2000": seed7777_rows,
        "selection_rationale": (
            "Spline Logistic Regression was selected as the production model over Stacking Ensemble "
            "(which achieved slightly higher 5-fold CV accuracy: 0.7175 vs. 0.7144) because Spline LR "
            "achieved higher CV ROC-AUC (0.7727 vs. 0.7707), higher untouched seed-7777 ROC-AUC (0.7668 vs. 0.7633), "
            "superior probability calibration (Brier 0.1938 vs. 0.1947 CV; 0.1964 vs. 0.1978 confirmation), "
            "4.2× lower inference latency (6.80 ms vs. 28.89 ms), zero extra tree/boosting dependencies "
            "(no CatBoost/XGBoost in production), and exact additive log-odds explainability."
        ),
    }


def main() -> None:
    if not settings.model_path.exists():
        raise FileNotFoundError(f"Serialized model not found at {settings.model_path}.")

    predictor = LeadPredictor.from_file(settings.model_path)
    df = pd.read_csv(DATA_PATH)
    X_raw = df[RAW_FEATURE_COLUMNS]
    y = df["outcome"].values
    _, X_test_raw, _, y_test = train_test_split(X_raw, y, test_size=0.20, stratify=y, random_state=42)

    # 1. Serialized Spline LR on Holdout (n=400)
    spline_holdout_probs = score_df_with_predictor(predictor, X_test_raw)
    spline_holdout_metrics = full_eval_metrics(y_test, spline_holdout_probs)

    # 2. Serialized Spline LR on Seed-2026 (n=2,000)
    df_2026 = generate_student_enquiries(n_rows=2000, seed=2026)
    probs_2026 = score_df_with_predictor(predictor, df_2026)
    metrics_2026 = full_eval_metrics(df_2026["outcome"].values, probs_2026)

    # 3. Serialized Spline LR & Baseline RF on Seed-7777 (n=2,000)
    df_7777 = generate_student_enquiries(n_rows=2000, seed=7777)
    probs_7777 = score_df_with_predictor(predictor, df_7777)
    metrics_7777 = full_eval_metrics(df_7777["outcome"].values, probs_7777)

    rf_seed7777_metrics = {}
    rf_holdout_metrics = {}
    if RF_BACKUP_PATH.exists():
        rf_bundle = joblib.load(RF_BACKUP_PATH)
        rf_pipe = rf_bundle["pipeline"]
        rf_holdout_metrics = full_eval_metrics(y_test, rf_pipe.predict_proba(X_test_raw)[:, 1])
        rf_seed7777_metrics = full_eval_metrics(
            df_7777["outcome"].values,
            rf_pipe.predict_proba(df_7777[RAW_FEATURE_COLUMNS])[:, 1],
        )

    # 4. 30 Curated Evaluation Cases
    eval_df = pd.read_csv(EVAL_PATH)
    eval_probs = score_df_with_predictor(predictor, eval_df)
    eval_y_true = eval_df["expected_outcome"].values
    eval_metrics = full_eval_metrics(eval_y_true, eval_probs)

    case_results = []
    for idx, (_, row) in enumerate(eval_df.iterrows()):
        req = EnquiryInput(
            enquiry_id=str(row["case_id"]),
            course=str(row["course"]),
            source=str(row["source"]),
            response_time_hours=float(row["response_time_hours"]),
            number_of_followups=int(row["number_of_followups"]),
            location=str(row["location"]),
        )
        res = predictor.predict_one(req)
        case_results.append(
            {
                "case_id": req.enquiry_id,
                "expected_outcome": int(row["expected_outcome"]),
                "predicted_outcome": int(res.conversion_probability >= 0.5),
                "lead_score": res.lead_score,
                "lead_category": res.lead_category,
                "next_action": res.next_action,
                "reasons": res.reasons,
                "warnings": res.warnings,
            }
        )

    # 5. Complete End-to-End API/Predictor Latency (including explanations!) & Memory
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

    monthly_hosting_usd = 7.0
    infra_cost_per_100 = (monthly_hosting_usd / (30 * 24 * 3600)) * total_100_sec
    mem_mb = float(
        subprocess.check_output(
            ["powershell", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64/1MB"]
        ).decode().strip()
    )

    opt_data = json.loads(OPT_RES_PATH.read_text(encoding="utf-8")) if OPT_RES_PATH.exists() else {}
    ctrl_data = json.loads(CTRL_RES_PATH.read_text(encoding="utf-8")) if CTRL_RES_PATH.exists() else {}

    model_comparison = build_15_model_comparison(
        opt_data, ctrl_data, spline_holdout_metrics, rf_holdout_metrics, rf_seed7777_metrics
    )

    consolidated = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(df) - len(y_test)),
        "test_rows": int(len(y_test)),
        "selected_model": "SplineLogisticRegression",
        "selection_criterion": "5-fold Stratified CV ROC-AUC, Calibration (Brier), Latency & Zero Extra Dependencies",
        "cv_results": {
            "SplineLogisticRegression": ctrl_data.get("experiment_4_cv_mean_std", {})
            .get("Spline LogisticRegression", {})
            .get("folds_summary", {}),
        },
        "holdout_test_results": {
            "SplineLogisticRegression": spline_holdout_metrics,
            **({"RandomForest (Baseline)": rf_holdout_metrics} if rf_holdout_metrics else {}),
        },
        "confirmation_evaluations": {
            "seed_2026_n2000": {"SplineLogisticRegression": metrics_2026},
            "seed_7777_n2000": {
                "SplineLogisticRegression": metrics_7777,
                **({"RandomForest (Baseline)": rf_seed7777_metrics} if rf_seed7777_metrics else {}),
            },
        },
        "independent_evaluation": {
            "metrics": {**eval_metrics, "count": int(len(eval_df))},
            "cases": case_results,
        },
        "model_comparison_15": model_comparison,
        "performance_and_cost": {
            "external_llm_api_cost_per_100_requests_usd": 0.0,
            "avg_prediction_latency_ms": round(avg_latency_ms, 3),
            "approx_throughput_req_per_sec": round(throughput_rps, 1),
            "estimated_infra_cost_per_100_requests_usd": round(infra_cost_per_100, 8),
            "process_memory_mb": round(mem_mb, 1),
            "infra_assumption": "Single-instance CPU hosting at $7/month ($0.0000027/sec) running sequentially",
        },
    }

    METRICS_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT_PATH.write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    print("=== Serialized SplineLogisticRegression Verification ===")
    print(f"Holdout (n=400)   -> Acc: {spline_holdout_metrics['accuracy']:.4f} | AUC: {spline_holdout_metrics['roc_auc']:.4f} | Brier: {spline_holdout_metrics['brier_score']:.4f} | P@10%: {spline_holdout_metrics['precision_at_10pct']:.4f}")
    print(f"Seed-2026 (n=2k)  -> Acc: {metrics_2026['accuracy']:.4f} | AUC: {metrics_2026['roc_auc']:.4f} | Brier: {metrics_2026['brier_score']:.4f} | P@10%: {metrics_2026['precision_at_10pct']:.4f}")
    print(f"Seed-7777 (n=2k)  -> Acc: {metrics_7777['accuracy']:.4f} | AUC: {metrics_7777['roc_auc']:.4f} | Brier: {metrics_7777['brier_score']:.4f} | P@10%: {metrics_7777['precision_at_10pct']:.4f}")
    if rf_seed7777_metrics:
        print(f"RF Backup (s7777) -> Acc: {rf_seed7777_metrics['accuracy']:.4f} | AUC: {rf_seed7777_metrics['roc_auc']:.4f} | Brier: {rf_seed7777_metrics['brier_score']:.4f} | P@10%: {rf_seed7777_metrics['precision_at_10pct']:.4f}")
    print(f"30 Curated Cases  -> Acc: {eval_metrics['accuracy']:.4f} | AUC: {eval_metrics['roc_auc']:.4f}")
    print(f"End-to-End Latency (incl. explanations): {avg_latency_ms:.3f} ms | Throughput: {throughput_rps:.1f} req/s | Memory: {mem_mb:.1f} MB")


if __name__ == "__main__":
    main()
