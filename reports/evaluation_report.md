# LeadIQ · Comprehensive Model Evaluation & Optimization Report

> **Important Note:** All metrics, charts, and comparisons are based on **synthetic, non-PII data** (`data/student_enquiries.csv`, n=2,000, and independent confirmation datasets `seed=2026`, `seed=7777`).

---

## 1. Executive Summary & Production Model Rationale

- **Selected Production Model**: **`SplineLogisticRegression`** (`SplineTransformer(n_knots=5, degree=3)` + `OneHotEncoder(handle_unknown="ignore")` + `StandardScaler` + `LogisticRegression(C=0.05)`).
- **Why Not Stacking Ensemble?** Even though `Stacking Ensemble` achieved slightly higher 5-fold CV accuracy (`0.7175` vs. `0.7144`), **`SplineLogisticRegression`** was selected because it achieved:
  1. **Higher ROC-AUC & PR-AUC** on both 5-fold CV (`0.7727` vs. `0.7707` AUC) and the untouched `seed=7777` confirmation set (`0.7668` vs. `0.7633` AUC).
  2. **Superior Probability Calibration**: Lowest Brier score (`0.1938` CV; `0.1964` on `seed=7777`).
  3. **Low Latency & Minimal Memory**: `9.977 ms` model-only `predict_proba` (`6.80 ms` CV benchmark) / `38.307 ms` complete end-to-end `predict_one` (incl. feature engineering + additive log-odds explanations), `150.38 MB` full-process RSS (`154.44 MB` peak)—requiring **zero** `xgboost`/`catboost`/`lightgbm` dependencies in production.
  4. **Exact Additive Log-Odds Explainability**: Every spline basis, one-hot category, binary indicator, and `source × course` interaction (split 50/50) sums mathematically to the exact log-odds delta relative to the training mean.

---

## 2. Serialized Production Model Evaluation (`models/lead_scoring_model.joblib`)

| Evaluation Dataset | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier | P@10% | P@20% | Lift@10% |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **5-Fold CV (`n=1,600`)** | `SplineLogisticRegression` | 0.7144 | 0.7340 | 0.7443 | 0.7388 | **0.7727** | 0.7934 | **0.1938** | 0.8812 | 0.8438 | 1.625× |
| **Original Holdout (`n=400`)** | `SplineLogisticRegression` | **0.6825** | **0.7273** | **0.6636** | **0.6940** | **0.7583** | **0.7945** | **0.1988** | **0.9500** | **0.8750** | **1.751×** |
| **Original Holdout (`n=400`)** | `RandomForest (Baseline)` | 0.6650 | 0.7219 | 0.6221 | 0.6683 | 0.7442 | 0.7770 | 0.2070 | N/A | N/A | N/A |
| **Confirmation (`seed=2026`, `n=2,000`)** | `SplineLogisticRegression` | 0.6905 | 0.7037 | 0.7204 | 0.7119 | 0.7571 | 0.7660 | 0.1997 | 0.8850 | 0.8225 | 1.667× |
| **Confirmation (`seed=7777`, `n=2,000`)** | **`SplineLogisticRegression`** | **0.7030** | **0.7110** | **0.7300** | **0.7203** | **0.7668** | **0.7677** | **0.1964** | **0.8750** | **0.8475** | **1.670×** |
| **Confirmation (`seed=7777`, `n=2,000`)** | `RandomForest (Baseline)` | 0.6910 | 0.7021 | 0.7147 | 0.7083 | 0.7534 | 0.7540 | 0.2027 | 0.8550 | 0.8175 | 1.632× |

*(Confusion Matrix on Holdout `n=400`: `[[129, 54], [73, 144]]`.)*

---

## 3. Complete 15-Model Comparison (5-Fold Stratified CV, `n = 1,600`)

*(Models are compared strictly on the same 5-fold CV split; `N/A` indicates metrics not computed during the initial raw-feature sweep.)*

| Model | Stage | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier | P@10% | P@20% | Latency (ms) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | Baseline (Raw) | 0.6713 | 0.6879 | 0.7212 | 0.7042 | 0.7286 | 0.7494 | 0.2104 | N/A | N/A | N/A |
| Random Forest (baseline) | Baseline (Raw) | 0.6963 | 0.7161 | 0.7293 | 0.7226 | 0.7581 | 0.7776 | 0.2002 | N/A | N/A | 67.47 |
| Extra Trees | Baseline (Raw) | 0.6731 | 0.6954 | 0.7074 | 0.7013 | 0.7317 | 0.7497 | 0.2093 | N/A | N/A | N/A |
| Gradient Boosting | Baseline (Raw) | 0.7056 | 0.7290 | 0.7281 | 0.7285 | 0.7557 | 0.7616 | 0.1996 | N/A | N/A | N/A |
| XGBoost | Baseline (Raw) | 0.6994 | 0.7201 | 0.7293 | 0.7247 | 0.7584 | 0.7732 | 0.1991 | N/A | N/A | N/A |
| LightGBM | Baseline (Raw) | 0.6863 | 0.7042 | 0.7270 | 0.7154 | 0.7415 | 0.7599 | 0.2084 | N/A | N/A | N/A |
| CatBoost | Baseline (Raw) | 0.7013 | 0.7247 | 0.7247 | 0.7247 | 0.7620 | 0.7706 | 0.1974 | N/A | N/A | N/A |
| HistGradientBoosting | Baseline (Raw) | 0.6844 | 0.7019 | 0.7270 | 0.7142 | 0.7394 | 0.7604 | 0.2097 | N/A | N/A | N/A |
| Optimized Logistic Regression | Engineered + Tuned | 0.7125 | 0.7317 | 0.7431 | 0.7371 | 0.7708 | 0.7904 | 0.1945 | 0.8750 | 0.8500 | 5.89 |
| Tuned CatBoost | Engineered + Tuned | 0.7081 | 0.7303 | 0.7339 | 0.7318 | 0.7661 | 0.7847 | 0.1967 | 0.8812 | 0.8531 | 9.41 |
| **Spline Logistic Regression** | **Selected Production** | **0.7144** | **0.7340** | **0.7443** | **0.7388** | **0.7727** | **0.7934** | **0.1938** | 0.8812 | 0.8438 | **6.80** |
| LR + CatBoost | Ensemble | 0.7113 | 0.7306 | 0.7420 | 0.7361 | 0.7716 | 0.7916 | 0.1940 | 0.8812 | 0.8500 | 13.48 |
| LR + Gradient Boosting | Ensemble | 0.7144 | 0.7353 | 0.7408 | 0.7379 | 0.7725 | 0.7921 | 0.1939 | 0.8938 | 0.8531 | 16.18 |
| LR + CatBoost + XGBoost | Ensemble | 0.7119 | 0.7319 | 0.7408 | 0.7362 | 0.7719 | 0.7922 | 0.1940 | 0.8938 | 0.8562 | 32.35 |
| Stacking Ensemble | Ensemble | 0.7175 | 0.7347 | 0.7512 | 0.7427 | 0.7707 | 0.7912 | 0.1947 | 0.8750 | 0.8625 | 28.89 |

---

## 4. 30-Case Scenario Sanity Check (`data/evaluation_cases.csv`)

- **Accuracy**: `100.0%` (`30 / 30`) | **Precision**: `1.0000` | **Recall**: `1.0000` | **ROC-AUC**: `1.0000`
- **Audit Note**: These 30 cases were authored as clear prototypical high/low/boundary scenarios and unseen categories; `68.25%` holdout / `70.30%` `seed=7777` accuracy represent unbiased generalization under `σ = 0.65` label noise (Bayes oracle ceiling: `70.70%` acc / `0.7762` AUC).

---

## 5. Cost, Latency, Memory & Real-World Strategy

- **External LLM API Cost**: **$0.00 / 100 requests** (pure local Scikit-learn + Additive Log-Odds; no external LLM API calls).
- **Infrastructure & Hosting Cost**: Separate from model inference—prototype hosting uses Render Free Web Service (512 MB RAM, subject to cold starts) and Streamlit Community Cloud free tier; always-on production SLAs require standard cloud compute (typically \$7–\$25/month).
- **Model-Only Inference Latency (`pipeline.predict_proba`)**: `9.977 ms` per single-row request (~100.2 req/sec, 200-run warmed local benchmark).
- **Complete End-to-End Prediction Latency (`LeadPredictor.predict_one`, incl. feature engineering + top-3 additive log-odds explanations + Pydantic response)**: `38.307 ms` (`26.1 req/sec`). Local benchmark latency excludes cloud network delays and cold starts.
- **Full-Process Memory Consumption**: `150.38 MB` RSS (`WorkingSet64`), `154.44 MB` peak (`PeakWorkingSet64`)—comfortably within Render's 512 MB free-tier limit.
- **Real-World Improvement Strategy**: Strip/hash PII before ingestion, add missingness indicators for CRM fields, recalibrate probabilities to observed real-world enrollment base rates, validate temporally across exam seasons, and audit counselor confounding.

---

## 6. Complete-Release Rollback Plan

Because `SplineLogisticRegression` uses a different feature pipeline and additive log-odds explainer than the previous `RandomForest` + SHAP release, rollback restores the **complete previous working release** (model artifact, `predictor.py`, `explainer.py`, and scripts) rather than swapping the `.joblib` file alone:
- **Git Rollback Tag**: `v1.0-rf-baseline` (tagged on commit `583c6eb`).
- **Rollback Command**: `git checkout v1.0-rf-baseline` (or `git revert` of the merge commit on `main`) followed by redeploying Render and Streamlit Cloud.
