"""
LeadIQ Model Optimization & Dataset Audit Experiments (Branch: model-optimization).

Runs Phases 1-6:
1. Dataset Audit & Theoretical Bayes-Optimal Ceiling
2. 8-Model Comparison (Raw vs. Engineered Features) via 5-fold Stratified CV
3. RandomizedSearchCV Hyperparameter Optimization (training split only)
4. Probability Calibration (Sigmoid vs. Isotonic) & OOF Threshold Tuning
5. Ranking Metrics (Precision@K, Recall@K, Lift@K)
6. Final Evaluation on 400-row Holdout + Untouched 2,000-row Confirmation Set (seed=2026)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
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
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.generate_dataset import generate_student_enquiries, sigmoid

DATA_PATH = Path("data/student_enquiries.csv")
OUT_JSON = Path("reports/optimization_results.json")

RAW_CAT = ["course", "source", "location"]
RAW_NUM = ["response_time_hours", "number_of_followups"]
RAW_COLS = RAW_CAT + RAW_NUM


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[RAW_COLS].copy()
    rt = out["response_time_hours"].astype(float).clip(lower=0.0)
    fu = out["number_of_followups"].astype(int).clip(lower=0)

    out["log_response_time"] = np.log1p(rt)
    out["rt_le_1h"] = (rt <= 1.0).astype(int)
    out["rt_1_4h"] = ((rt > 1.0) & (rt <= 4.0)).astype(int)
    out["rt_4_12h"] = ((rt > 4.0) & (rt <= 12.0)).astype(int)
    out["rt_gt_12h"] = (rt > 12.0).astype(int)

    out["fu_zero"] = (fu == 0).astype(int)
    out["fu_one"] = (fu == 1).astype(int)
    out["fu_sweet_spot"] = ((fu >= 2) & (fu <= 4)).astype(int)
    out["fu_five"] = (fu == 5).astype(int)
    out["fu_excessive"] = (fu >= 6).astype(int)
    out["fu_squared"] = fu ** 2
    out["rt_x_fu"] = out["log_response_time"] * fu

    out["is_high_intent_source"] = out["source"].isin(["Walk-in", "Referral"]).astype(int)
    out["source_x_course"] = out["source"].astype(str) + "__" + out["course"].astype(str)
    return out


ENG_CAT = ["course", "source", "location", "source_x_course"]
ENG_NUM = [
    "response_time_hours",
    "number_of_followups",
    "log_response_time",
    "rt_le_1h",
    "rt_1_4h",
    "rt_4_12h",
    "rt_gt_12h",
    "fu_zero",
    "fu_one",
    "fu_sweet_spot",
    "fu_five",
    "fu_excessive",
    "fu_squared",
    "rt_x_fu",
    "is_high_intent_source",
]


def make_preprocessor(cat_cols: list[str], num_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ]
    )


def compute_bayes_oracle_metrics(df: pd.DataFrame) -> dict:
    """Compute theoretical Bayes-optimal Accuracy and ROC-AUC from the noiseless latent DGP."""
    source_effect = {
        "Walk-in": 1.15, "Referral": 1.05, "Website": 0.25,
        "Google Ads": 0.10, "Facebook": -0.35, "Instagram": -0.55,
    }
    course_effect = {
        "AI/ML": 0.35, "Data Science": 0.25, "Full Stack Development": 0.20,
        "Python": 0.15, "Java": 0.00, "Digital Marketing": -0.25,
    }
    location_effect = {
        "Hyderabad": 0.35, "Bengaluru": 0.30, "Chennai": 0.10,
        "Pune": 0.15, "Vijayawada": -0.05, "Other": -0.30,
    }
    rt = df["response_time_hours"].values
    fu = df["number_of_followups"].values

    log_odds = np.full(len(df), -0.85, dtype=float)
    for i in range(len(df)):
        log_odds[i] += source_effect[df["source"].iloc[i]]
        log_odds[i] += course_effect[df["course"].iloc[i]]
        log_odds[i] += location_effect[df["location"].iloc[i]]

    log_odds += np.where(rt <= 1.0, 0.95, np.where(rt <= 4.0, 0.40, np.where(rt <= 12.0, -0.30, -1.05)))
    log_odds += np.select(
        [fu == 0, fu == 1, (fu >= 2) & (fu <= 4), fu == 5, fu >= 6],
        [-0.95, 0.10, 0.80, 0.25, -0.35],
    )
    oracle_prob = sigmoid(log_odds)
    y = df["outcome"].values
    return {
        "bayes_accuracy": round(float(accuracy_score(y, (oracle_prob >= 0.5).astype(int))), 4),
        "bayes_roc_auc": round(float(roc_auc_score(y, oracle_prob)), 4),
        "bayes_brier": round(float(brier_score_loss(y, oracle_prob)), 4),
    }


def eval_probs(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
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
    }


def ranking_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    base_rate = float(np.mean(y_true))
    total_pos = int(np.sum(y_true))
    n = len(y_true)
    out = {}
    for pct in (10, 20, 30, 50):
        k = max(1, int(round(n * pct / 100.0)))
        top_k = y_sorted[:k]
        prec_k = float(np.mean(top_k))
        rec_k = float(np.sum(top_k) / total_pos) if total_pos > 0 else 0.0
        lift_k = prec_k / base_rate if base_rate > 0 else 0.0
        out[f"top_{pct}pct"] = {
            "k": k,
            "precision_at_k": round(prec_k, 4),
            "recall_at_k": round(rec_k, 4),
            "lift_at_k": round(lift_k, 3),
        }
    return out


def get_models() -> dict:
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return {
        "LogisticRegression": LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, max_depth=8, min_samples_leaf=8, random_state=42, n_jobs=-1),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=250, max_depth=10, min_samples_leaf=6, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=3, random_state=42),
        "HistGradientBoosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=20, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=180, learning_rate=0.05, max_depth=3, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=42, n_jobs=-1),
        "LightGBM": LGBMClassifier(n_estimators=180, learning_rate=0.05, num_leaves=15, min_child_samples=20, random_state=42, verbose=-1, n_jobs=-1),
        "CatBoost": CatBoostClassifier(iterations=220, learning_rate=0.05, depth=4, random_seed=42, verbose=0),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df_confirm = generate_student_enquiries(n_rows=2000, seed=2026)

    # Phase 1: Dataset Audit
    audit = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "positive_rate": round(float(df["outcome"].mean()), 4),
        "numeric_correlations_with_outcome": {
            "response_time_hours": round(float(df["response_time_hours"].corr(df["outcome"])), 4),
            "number_of_followups": round(float(df["number_of_followups"].corr(df["outcome"])), 4),
        },
        "bayes_oracle_original_2000": compute_bayes_oracle_metrics(df),
        "bayes_oracle_confirm_2000": compute_bayes_oracle_metrics(df_confirm),
    }

    # Split exactly as production training (80/20 stratified, random_state=42)
    X_raw = df[RAW_COLS]
    X_eng = engineer_features(df)
    y = df["outcome"].values

    X_tr_raw, X_te_raw, y_train, y_test = train_test_split(X_raw, y, test_size=0.20, stratify=y, random_state=42)
    X_tr_eng, X_te_eng, _, _ = train_test_split(X_eng, y, test_size=0.20, stratify=y, random_state=42)

    X_conf_raw = df_confirm[RAW_COLS]
    X_conf_eng = engineer_features(df_confirm)
    y_conf = df_confirm["outcome"].values

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = get_models()

    # Phase 2 & 4: 8-Model CV Comparison (Raw vs Engineered)
    cv_raw_results = {}
    cv_eng_results = {}
    for name, clf in models.items():
        pipe_raw = Pipeline([("preprocessor", make_preprocessor(RAW_CAT, RAW_NUM)), ("classifier", clf)])
        oof_raw = cross_val_predict(pipe_raw, X_tr_raw, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_raw_results[name] = eval_probs(y_train, oof_raw)

        pipe_eng = Pipeline([("preprocessor", make_preprocessor(ENG_CAT, ENG_NUM)), ("classifier", clf)])
        oof_eng = cross_val_predict(pipe_eng, X_tr_eng, y_train, cv=cv, method="predict_proba")[:, 1]
        cv_eng_results[name] = eval_probs(y_train, oof_eng)

    # Phase 3: Hyperparameter Optimization (5-fold CV on training data only, engineered features)
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    search_spaces = {
        "LogisticRegression": (
            LogisticRegression(max_iter=1500, random_state=42),
            {"classifier__C": [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]},
            16,
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [150, 250, 350],
                "classifier__max_depth": [4, 6, 8, 10, None],
                "classifier__min_samples_leaf": [4, 8, 12, 16],
                "classifier__max_features": ["sqrt", 0.5, 0.7],
            },
            20,
        ),
        "GradientBoosting": (
            GradientBoostingClassifier(random_state=42),
            {
                "classifier__n_estimators": [80, 120, 180, 240],
                "classifier__learning_rate": [0.02, 0.03, 0.05, 0.08],
                "classifier__max_depth": [2, 3, 4],
                "classifier__subsample": [0.75, 0.85, 1.0],
                "classifier__min_samples_leaf": [5, 10, 18],
            },
            20,
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", random_state=42, n_jobs=-1),
            {
                "classifier__n_estimators": [100, 160, 220],
                "classifier__learning_rate": [0.02, 0.04, 0.06],
                "classifier__max_depth": [2, 3, 4],
                "classifier__subsample": [0.75, 0.9],
                "classifier__colsample_bytree": [0.7, 0.9],
                "classifier__reg_lambda": [1.0, 3.0, 8.0],
            },
            20,
        ),
        "LightGBM": (
            LGBMClassifier(random_state=42, verbose=-1, n_jobs=-1),
            {
                "classifier__n_estimators": [100, 160, 220],
                "classifier__learning_rate": [0.02, 0.04, 0.06],
                "classifier__num_leaves": [7, 15, 25],
                "classifier__min_child_samples": [15, 25, 40],
                "classifier__reg_lambda": [0.5, 2.0, 5.0],
            },
            20,
        ),
    }

    tuned_results = {}
    tuned_estimators = {}
    for name, (base_clf, param_dist, n_iter) in search_spaces.items():
        pipe = Pipeline([("preprocessor", make_preprocessor(ENG_CAT, ENG_NUM)), ("classifier", base_clf)])
        rs = RandomizedSearchCV(
            pipe,
            param_distributions=param_dist,
            n_iter=min(n_iter, int(np.prod([len(v) for v in param_dist.values()]))),
            cv=cv,
            scoring="roc_auc",
            random_state=42,
            n_jobs=-1,
        )
        rs.fit(X_tr_eng, y_train)
        oof_tuned = cross_val_predict(rs.best_estimator_, X_tr_eng, y_train, cv=cv, method="predict_proba")[:, 1]
        tuned_results[name] = {
            "best_params": {k.replace("classifier__", ""): v for k, v in rs.best_params_.items()},
            "cv_roc_auc": round(float(rs.best_score_), 4),
            "oof_metrics": eval_probs(y_train, oof_tuned),
        }
        tuned_estimators[name] = rs.best_estimator_

    # Select best tuned model strictly by CV ROC-AUC
    best_name = max(tuned_results, key=lambda k: tuned_results[k]["cv_roc_auc"])
    best_est = tuned_estimators[best_name]

    # Phase 5: Calibration (Uncalibrated vs Sigmoid vs Isotonic) & OOF Threshold Tuning
    oof_uncal = cross_val_predict(best_est, X_tr_eng, y_train, cv=cv, method="predict_proba")[:, 1]
    cal_sig = CalibratedClassifierCV(best_est, method="sigmoid", cv=cv)
    oof_sig = cross_val_predict(cal_sig, X_tr_eng, y_train, cv=cv, method="predict_proba")[:, 1]
    cal_iso = CalibratedClassifierCV(best_est, method="isotonic", cv=cv)
    oof_iso = cross_val_predict(cal_iso, X_tr_eng, y_train, cv=cv, method="predict_proba")[:, 1]

    # OOF optimal threshold for F1
    thresholds = np.linspace(0.30, 0.70, 41)
    best_th = float(max(thresholds, key=lambda th: f1_score(y_train, (oof_uncal >= th).astype(int))))

    calibration_comparison = {
        "uncalibrated_oof": eval_probs(y_train, oof_uncal, threshold=0.5),
        "sigmoid_oof": eval_probs(y_train, oof_sig, threshold=0.5),
        "isotonic_oof": eval_probs(y_train, oof_iso, threshold=0.5),
        "optimal_f1_threshold": round(best_th, 2),
        "uncalibrated_oof_opt_th": eval_probs(y_train, oof_uncal, threshold=best_th),
    }

    # Fit baseline RF (raw) & best tuned model (eng) on full training split
    baseline_rf = Pipeline([("preprocessor", make_preprocessor(RAW_CAT, RAW_NUM)), ("classifier", models["RandomForest"])])
    baseline_rf.fit(X_tr_raw, y_train)
    best_est.fit(X_tr_eng, y_train)

    # Latency measurement (100 single predictions)
    sample_raw = X_te_raw.iloc[[0]]
    sample_eng = X_te_eng.iloc[[0]]
    t0 = time.perf_counter()
    for _ in range(100):
        baseline_rf.predict_proba(sample_raw)
    base_lat_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0

    t1 = time.perf_counter()
    for _ in range(100):
        best_est.predict_proba(sample_eng)
    best_lat_ms = ((time.perf_counter() - t1) / 100.0) * 1000.0

    # Phase 6: Final Holdout (400 rows) + Untouched Confirmation Set (2,000 rows, seed=2026)
    base_holdout_probs = baseline_rf.predict_proba(X_te_raw)[:, 1]
    best_holdout_probs = best_est.predict_proba(X_te_eng)[:, 1]

    base_conf_probs = baseline_rf.predict_proba(X_conf_raw)[:, 1]
    best_conf_probs = best_est.predict_proba(X_conf_eng)[:, 1]

    mem_mb = float(
        subprocess.check_output(
            ["powershell", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64/1MB"]
        ).decode().strip()
    )

    results = {
        "phase1_audit": audit,
        "phase2_cv_raw_features": cv_raw_results,
        "phase4_cv_engineered_features": cv_eng_results,
        "phase3_tuned_models": tuned_results,
        "selected_optimized_model": best_name,
        "phase5_calibration_and_threshold": calibration_comparison,
        "phase6_final_evaluation": {
            "holdout_400_previously_examined": {
                "baseline_rf_raw": eval_probs(y_test, base_holdout_probs),
                "optimized_model": eval_probs(y_test, best_holdout_probs),
                "optimized_model_opt_th": eval_probs(y_test, best_holdout_probs, threshold=best_th),
                "ranking_baseline": ranking_metrics(y_test, base_holdout_probs),
                "ranking_optimized": ranking_metrics(y_test, best_holdout_probs),
            },
            "untouched_confirmation_2000_seed2026": {
                "baseline_rf_raw": eval_probs(y_conf, base_conf_probs),
                "optimized_model": eval_probs(y_conf, best_conf_probs),
                "optimized_model_opt_th": eval_probs(y_conf, best_conf_probs, threshold=best_th),
                "ranking_baseline": ranking_metrics(y_conf, base_conf_probs),
                "ranking_optimized": ranking_metrics(y_conf, best_conf_probs),
            },
            "latency_ms": {
                "baseline_rf_single_predict_proba": round(base_lat_ms, 3),
                "optimized_single_predict_proba": round(best_lat_ms, 3),
            },
            "process_memory_mb": round(mem_mb, 1),
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved optimization results -> {OUT_JSON}")
    print(f"Bayes Oracle (Original 2k): Acc={audit['bayes_oracle_original_2000']['bayes_accuracy']} | AUC={audit['bayes_oracle_original_2000']['bayes_roc_auc']}")
    print(f"Selected Optimized Model: {best_name} (CV AUC={tuned_results[best_name]['cv_roc_auc']})")
    print(f"Holdout (400) -> Baseline AUC={results['phase6_final_evaluation']['holdout_400_previously_examined']['baseline_rf_raw']['roc_auc']} | Optimized AUC={results['phase6_final_evaluation']['holdout_400_previously_examined']['optimized_model']['roc_auc']}")
    print(f"Untouched (2000) -> Baseline AUC={results['phase6_final_evaluation']['untouched_confirmation_2000_seed2026']['baseline_rf_raw']['roc_auc']} | Optimized AUC={results['phase6_final_evaluation']['untouched_confirmation_2000_seed2026']['optimized_model']['roc_auc']}")


if __name__ == "__main__":
    main()
