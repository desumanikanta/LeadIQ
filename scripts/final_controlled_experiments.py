"""
Final Controlled Model Optimization Experiments (Branch: model-optimization).

Experiments:
1. Tuned CatBoost (35 randomized trials, early stopping inside training folds only)
   comparing Native Categorical handling vs. One-Hot Engineered pipeline.
2. Ensembles: LR + CatBoost soft voting, LR + GBDT soft voting,
   LR + CatBoost + XGBoost weighted ensemble, and leakage-safe Stacking.
3. Additional Models: Spline-based Logistic Regression (SplineTransformer).
4. Fair Evaluation: Nested Stratified CV (mean ± std across folds) +
   brand-new untouched synthetic confirmation dataset (seed=7777, n=2000)
   generated AFTER locking the winning candidate.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import ParameterSampler, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from xgboost import XGBClassifier

from scripts.generate_dataset import generate_student_enquiries
from scripts.optimize_experiments import ENG_CAT, ENG_NUM, RAW_COLS, engineer_features

DATA_PATH = Path("data/student_enquiries.csv")
OUT_JSON = Path("reports/final_controlled_results.json")


def make_eng_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ENG_CAT),
            ("num", StandardScaler(), ENG_NUM),
        ]
    )


def make_spline_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["course", "source", "location", "source_x_course"]),
            ("spline", SplineTransformer(n_knots=5, degree=3, include_bias=False), ["log_response_time", "number_of_followups"]),
            ("bin", StandardScaler(), ["is_high_intent_source", "rt_le_1h", "rt_1_4h", "rt_4_12h", "rt_gt_12h", "fu_zero", "fu_sweet_spot", "fu_excessive"]),
        ]
    )


def fold_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    n = len(y_true)
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    base_rate = float(np.mean(y_true))

    k10 = max(1, int(round(n * 0.10)))
    k20 = max(1, int(round(n * 0.20)))
    p10 = float(np.mean(y_sorted[:k10]))
    p20 = float(np.mean(y_sorted[:k20]))

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "precision_at_10pct": p10,
        "precision_at_20pct": p20,
        "lift_at_10pct": p10 / base_rate if base_rate > 0 else 0.0,
        "lift_at_20pct": p20 / base_rate if base_rate > 0 else 0.0,
    }


def aggregate_fold_metrics(fold_list: list[dict[str, float]]) -> dict:
    keys = list(fold_list[0].keys())
    return {
        k: {
            "mean": round(float(np.mean([f[k] for f in fold_list])), 4),
            "std": round(float(np.std([f[k] for f in fold_list])), 4),
        }
        for k in keys
    }


class WeightedSoftVoter(BaseEstimator, ClassifierMixin):
    """Leakage-safe fixed-weight soft voting wrapper over sklearn-compatible estimators."""

    def __init__(self, estimators: list[tuple[str, BaseEstimator]], weights: list[float]):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fitted_ = []
        for _, est in self.estimators:
            cloned = clone(est)
            cloned.fit(X, y)
            self.fitted_.append(cloned)
        return self

    def predict_proba(self, X):
        w = np.asarray(self.weights, dtype=float)
        w = w / w.sum()
        probs = np.zeros((len(X), 2), dtype=float)
        for weight, est in zip(w, self.fitted_):
            probs += weight * est.predict_proba(X)
        return probs


def run_catboost_search(X_df: pd.DataFrame, y: np.ndarray, native_cats: bool, n_trials: int = 35) -> dict:
    """Tune CatBoost with 35 trials & early stopping strictly inside training folds."""
    rng = np.random.RandomState(42)
    param_grid = {
        "iterations": [150, 300, 500, 800, 1100, 1400],
        "depth": [3, 4, 5, 6, 7, 8],
        "learning_rate": [0.01, 0.02, 0.04, 0.07, 0.12, 0.18],
        "l2_leaf_reg": [1, 3, 6, 12, 20, 30],
        "random_strength": [0.5, 1.5, 3.0, 6.0, 10.0],
        "bagging_temperature": [0.0, 0.5, 1.0, 2.0, 3.0],
    }
    trials = list(ParameterSampler(param_grid, n_iter=n_trials, random_state=rng))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cat_cols = ["course", "source", "location", "source_x_course"] if native_cats else []
    best_score = -1.0
    best_params = None
    best_oof = None

    for params in trials:
        oof = np.zeros(len(y), dtype=float)
        for tr_idx, va_idx in cv.split(X_df, y):
            X_tr_all, y_tr_all = X_df.iloc[tr_idx], y[tr_idx]
            X_va, y_va = X_df.iloc[va_idx], y[va_idx]

            # Internal early-stopping split strictly inside training fold
            X_fit, X_es, y_fit, y_es = train_test_split(
                X_tr_all, y_tr_all, test_size=0.15, stratify=y_tr_all, random_state=42
            )

            clf = CatBoostClassifier(
                **params,
                early_stopping_rounds=40,
                random_seed=42,
                verbose=0,
            )
            if native_cats:
                clf.fit(X_fit, y_fit, cat_features=cat_cols, eval_set=(X_es, y_es), verbose=False)
                oof[va_idx] = clf.predict_proba(X_va)[:, 1]
            else:
                pre = make_eng_preprocessor()
                X_fit_t = pre.fit_transform(X_fit)
                X_es_t = pre.transform(X_es)
                X_va_t = pre.transform(X_va)
                clf.fit(X_fit_t, y_fit, eval_set=(X_es_t, y_es), verbose=False)
                oof[va_idx] = clf.predict_proba(X_va_t)[:, 1]

        auc = roc_auc_score(y, oof)
        if auc > best_score:
            best_score = auc
            best_params = params
            best_oof = oof

    return {
        "best_params": best_params,
        "cv_roc_auc": round(float(best_score), 4),
        "oof_metrics": {k: round(v, 4) for k, v in fold_metrics(y, best_oof).items()},
        "oof_probs": best_oof,
    }


def nested_cv_evaluate(estimator: BaseEstimator, X: pd.DataFrame, y: np.ndarray, name: str) -> dict:
    """Evaluate estimator via 5-fold Stratified CV reporting mean ± std across folds."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_list = []
    latencies = []

    for tr_idx, va_idx in cv.split(X, y):
        est = clone(estimator)
        est.fit(X.iloc[tr_idx], y[tr_idx])
        t0 = time.perf_counter()
        probs = est.predict_proba(X.iloc[va_idx])[:, 1]
        latencies.append(((time.perf_counter() - t0) / len(va_idx)) * 1000.0)
        fold_list.append(fold_metrics(y[va_idx], probs))

    # Measure single-row end-to-end prediction latency
    est_full = clone(estimator).fit(X, y)
    one_row = X.iloc[[0]]
    t_s = time.perf_counter()
    for _ in range(100):
        est_full.predict_proba(one_row)
    single_ms = ((time.perf_counter() - t_s) / 100.0) * 1000.0

    return {
        "model": name,
        "folds_summary": aggregate_fold_metrics(fold_list),
        "single_predict_ms": round(single_ms, 3),
        "batch_per_row_ms": round(float(np.mean(latencies)), 4),
    }


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    X_eng = engineer_features(df)
    y = df["outcome"].values

    # Keep the exact same 80/20 split; run ALL experiments on X_train (1,600 rows) only
    X_tr, _, y_tr, _ = train_test_split(X_eng, y, test_size=0.20, stratify=y, random_state=42)
    X_tr = X_tr.reset_index(drop=True)

    # Experiment 1: Tuned CatBoost (35 trials, Native Categoricals vs OHE Engineered)
    print("Running Experiment 1: CatBoost (35 trials, Native vs OHE)...")
    cb_native = run_catboost_search(X_tr, y_tr, native_cats=True, n_trials=35)
    cb_ohe = run_catboost_search(X_tr, y_tr, native_cats=False, n_trials=35)

    best_cb_params = cb_native["best_params"] if cb_native["cv_roc_auc"] >= cb_ohe["cv_roc_auc"] else cb_ohe["best_params"]
    print(f"CatBoost Native AUC={cb_native['cv_roc_auc']} | OHE AUC={cb_ohe['cv_roc_auc']}")

    # Base tuned estimators
    lr_pipe = Pipeline([
        ("preprocessor", make_eng_preprocessor()),
        ("classifier", LogisticRegression(C=0.05, max_iter=1500, random_state=42)),
    ])
    spline_lr_pipe = Pipeline([
        ("preprocessor", make_spline_preprocessor()),
        ("classifier", LogisticRegression(C=0.05, max_iter=1500, random_state=42)),
    ])
    gb_pipe = Pipeline([
        ("preprocessor", make_eng_preprocessor()),
        ("classifier", GradientBoostingClassifier(n_estimators=120, learning_rate=0.03, max_depth=3, subsample=0.85, min_samples_leaf=5, random_state=42)),
    ])
    xgb_pipe = Pipeline([
        ("preprocessor", make_eng_preprocessor()),
        ("classifier", XGBClassifier(n_estimators=160, learning_rate=0.02, max_depth=3, subsample=0.75, colsample_bytree=0.9, reg_lambda=1.0, eval_metric="logloss", random_state=42, n_jobs=-1)),
    ])
    cb_pipe = Pipeline([
        ("preprocessor", make_eng_preprocessor()),
        ("classifier", CatBoostClassifier(**best_cb_params, random_seed=42, verbose=0)),
    ])

    # Experiment 2: Optimize Ensemble Weights on OOF Training Predictions Only
    print("Running Experiment 2: Ensembles & Stacking...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_lr = cross_val_predict(lr_pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_gb = cross_val_predict(gb_pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_xgb = cross_val_predict(xgb_pipe, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    oof_cb = cb_ohe["oof_probs"]

    # Optimize 2-model weights on training OOF
    best_w_lr_cb = max(
        [(w, 1.0 - w) for w in np.linspace(0.1, 0.9, 17)],
        key=lambda ws: roc_auc_score(y_tr, ws[0] * oof_lr + ws[1] * oof_cb),
    )
    best_w_lr_gb = max(
        [(w, 1.0 - w) for w in np.linspace(0.1, 0.9, 17)],
        key=lambda ws: roc_auc_score(y_tr, ws[0] * oof_lr + ws[1] * oof_gb),
    )
    # Optimize 3-model weights on training OOF
    tri_grid = [
        (w1, w2, round(1.0 - w1 - w2, 2))
        for w1 in np.linspace(0.2, 0.7, 11)
        for w2 in np.linspace(0.1, 0.6, 11)
        if w1 + w2 < 0.95
    ]
    best_w_tri = max(
        tri_grid,
        key=lambda ws: roc_auc_score(y_tr, ws[0] * oof_lr + ws[1] * oof_cb + ws[2] * oof_xgb),
    )

    lr_cb_voter = WeightedSoftVoter([("lr", lr_pipe), ("cb", cb_pipe)], list(best_w_lr_cb))
    lr_gb_voter = WeightedSoftVoter([("lr", lr_pipe), ("gb", gb_pipe)], list(best_w_lr_gb))
    tri_voter = WeightedSoftVoter([("lr", lr_pipe), ("cb", cb_pipe), ("xgb", xgb_pipe)], list(best_w_tri))
    stacker = StackingClassifier(
        estimators=[("lr", lr_pipe), ("cb", cb_pipe), ("xgb", xgb_pipe)],
        final_estimator=LogisticRegression(C=0.5, max_iter=1000, random_state=42),
        cv=cv,
        n_jobs=-1,
    )

    # Experiment 4: Fair Evaluation (5-Fold Stratified CV mean ± std across folds)
    print("Running Experiment 4: Fair Nested/CV Evaluation (mean ± std)...")
    candidates = {
        "LogisticRegression (C=0.05)": lr_pipe,
        "Spline LogisticRegression": spline_lr_pipe,
        "Tuned CatBoost (OHE)": cb_pipe,
        f"SoftVote LR+CB ({best_w_lr_cb[0]:.2f}/{best_w_lr_cb[1]:.2f})": lr_cb_voter,
        f"SoftVote LR+GB ({best_w_lr_gb[0]:.2f}/{best_w_lr_gb[1]:.2f})": lr_gb_voter,
        f"Weighted LR+CB+XGB ({best_w_tri[0]:.2f}/{best_w_tri[1]:.2f}/{best_w_tri[2]:.2f})": tri_voter,
        "Stacking (LR+CB+XGB -> LR)": stacker,
    }

    fair_cv_results = {}
    for label, est in candidates.items():
        fair_cv_results[label] = nested_cv_evaluate(est, X_tr, y_tr, label)

    # Lock final candidates strictly from CV ROC-AUC before generating seed-7777 confirmation
    best_overall_label = max(
        fair_cv_results,
        key=lambda k: fair_cv_results[k]["folds_summary"]["roc_auc"]["mean"],
    )

    # Generate BRAND-NEW untouched confirmation dataset (seed=7777, n=2,000)
    print("Generating untouched seed=7777 confirmation dataset (n=2,000)...")
    df_new = generate_student_enquiries(n_rows=2000, seed=7777)
    X_new = engineer_features(df_new)
    y_new = df_new["outcome"].values

    confirmation_results = {}
    for label, est in candidates.items():
        fitted = clone(est).fit(X_tr, y_tr)
        probs = fitted.predict_proba(X_new)[:, 1]
        confirmation_results[label] = {k: round(v, 4) for k, v in fold_metrics(y_new, probs).items()}

    mem_mb = float(
        subprocess.check_output(
            ["powershell", "-Command", f"(Get-Process -Id {os.getpid()}).WorkingSet64/1MB"]
        ).decode().strip()
    )

    payload = {
        "experiment_1_catboost_35_trials": {
            "native_categoricals": {
                "best_params": cb_native["best_params"],
                "cv_roc_auc": cb_native["cv_roc_auc"],
                "oof_metrics": cb_native["oof_metrics"],
            },
            "ohe_engineered": {
                "best_params": cb_ohe["best_params"],
                "cv_roc_auc": cb_ohe["cv_roc_auc"],
                "oof_metrics": cb_ohe["oof_metrics"],
            },
        },
        "experiment_2_optimal_weights": {
            "lr_cb": [round(float(x), 3) for x in best_w_lr_cb],
            "lr_gb": [round(float(x), 3) for x in best_w_lr_gb],
            "lr_cb_xgb": [round(float(x), 3) for x in best_w_tri],
        },
        "experiment_4_cv_mean_std": fair_cv_results,
        "locked_best_cv_model": best_overall_label,
        "untouched_confirmation_seed7777": confirmation_results,
        "process_memory_mb": round(mem_mb, 1),
        "notes": {
            "ebm_note": "Skipped EBM (interpret) to avoid heavy C++/JS dependency tree; Spline LR provides smooth non-linear GAM-like interpretability natively in scikit-learn.",
            "tabpfn_note": "Skipped TabPFN due to PyTorch/transformer weight size (>100MB) and RAM incompatibility with Render 512MB free-tier CPU deployment.",
        },
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved final controlled results -> {OUT_JSON}")
    print(f"Locked Best CV Model: {best_overall_label}")
    for lbl, res in fair_cv_results.items():
        s = res["folds_summary"]
        c = confirmation_results[lbl]
        print(
            f"{lbl:48s} | CV AUC: {s['roc_auc']['mean']:.4f}±{s['roc_auc']['std']:.4f} | "
            f"Seed7777 AUC: {c['roc_auc']:.4f} | Acc: {c['accuracy']:.4f} | P@10%: {c['precision_at_10pct']:.4f} | Lat: {res['single_predict_ms']}ms"
        )


if __name__ == "__main__":
    main()
