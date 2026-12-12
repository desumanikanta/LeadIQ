# LeadIQ — Final Controlled Model Optimization Report

> **Branch:** `model-optimization` (`main` and production `models/lead_scoring_model.joblib` remain untouched pending approval).

---

## 1. Experiment 1: Optimized CatBoost (35 Randomized Trials, Internal Early Stopping)

Tuned `iterations` (`150–1400`), `depth` (`3–8`), `learning_rate` (`0.01–0.18`), `l2_leaf_reg` (`1–30`), `random_strength` (`0.5–10.0`), and `bagging_temperature` (`0.0–3.0`) using `early_stopping_rounds=40` strictly on an internal 85/15 split inside each training fold:

| CatBoost Variant | Best Hyperparameters | 5-Fold CV ROC-AUC | OOF Accuracy | OOF PR-AUC | OOF Brier |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Native Categoricals | `depth=4, lr=0.02, l2=6, iter=800, rs=0.5, bag=0.0` | 0.7640 | 0.7037 | 0.7752 | 0.1966 |
| **OHE Engineered** | `depth=4, lr=0.01, l2=20, iter=1400, rs=0.5, bag=3.0` | **0.7670** | **0.7150** | **0.7825** | **0.1954** |

---

## 2. Experiment 2 & 3: Ensembles, Stacking & Spline Logistic Regression

Optimal OOF weights (training data only):
- `LR + CatBoost`: `0.70 / 0.30`
- `LR + GradientBoosting`: `0.70 / 0.30`
- `LR + CatBoost + XGBoost`: `0.70 / 0.10 / 0.20`
- **Additional Models**:
  - **Spline-based Logistic Regression** (`SplineTransformer(n_knots=5, degree=3)` on `log_response_time` and `number_of_followups` + One-Hot categoricals + `LogisticRegression(C=0.05)`): evaluated natively in `scikit-learn`.
  - **EBM / TabPFN**: Skipped to avoid heavy C++/JS (`interpret`) and PyTorch/transformer (`>100 MB`) dependencies incompatible with Render's 512 MB free-tier CPU limit.

---

## 3. Experiment 4: Fair 5-Fold Stratified CV (`mean ± std`) & Untouched `seed=7777` Confirmation

### 5-Fold Stratified CV on Training Data (`n = 1,600`)

| Model | Accuracy | ROC-AUC | PR-AUC | Brier | P@10% | P@20% | Lift@10% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spline LogisticRegression** | 0.7144 ±0.0236 | **0.7727 ±0.0252** | **0.7934 ±0.0245** | **0.1938 ±0.0089** | 0.8812 ±0.0415 | 0.8438 ±0.0474 | 1.625× | 6.798 |
| SoftVote LR+GB (0.70/0.30) | 0.7144 ±0.0225 | 0.7725 ±0.0270 | 0.7921 ±0.0278 | 0.1939 ±0.0096 | **0.8938 ±0.0375** | 0.8531 ±0.0378 | **1.648×** | 16.179 |
| Weighted LR+CB+XGB | 0.7119 ±0.0253 | 0.7719 ±0.0269 | 0.7922 ±0.0271 | 0.1940 ±0.0096 | **0.8938 ±0.0375** | 0.8562 ±0.0412 | **1.648×** | 32.354 |
| SoftVote LR+CB (0.70/0.30) | 0.7113 ±0.0238 | 0.7716 ±0.0267 | 0.7916 ±0.0264 | 0.1940 ±0.0100 | 0.8812 ±0.0364 | 0.8500 ±0.0449 | 1.625× | 13.482 |
| LogisticRegression (C=0.05) | 0.7125 ±0.0253 | 0.7708 ±0.0244 | 0.7904 ±0.0258 | 0.1945 ±0.0088 | 0.8750 ±0.0442 | 0.8500 ±0.0415 | 1.613× | **5.893** |
| Stacking (LR+CB+XGB -> LR) | **0.7175 ±0.0264** | 0.7707 ±0.0293 | 0.7912 ±0.0279 | 0.1947 ±0.0106 | 0.8750 ±0.0442 | **0.8625 ±0.0362** | 1.613× | 28.888 |
| Tuned CatBoost (OHE) | 0.7081 ±0.0308 | 0.7661 ±0.0315 | 0.7847 ±0.0304 | 0.1967 ±0.0131 | 0.8812 ±0.0459 | 0.8531 ±0.0415 | 1.625× | 9.409 |

### Brand-New Untouched Confirmation Dataset (`n = 2,000`, `seed = 7777`)

*(Generated AFTER locking `Spline LogisticRegression` from CV results above)*

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC | Brier | P@10% | P@20% | Lift@10% |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spline LogisticRegression** | 0.7030 | 0.7110 | 0.7300 | 0.7203 | **0.7668** | **0.7677** | **0.1964** | 0.8750 | **0.8475** | 1.670× |
| LogisticRegression (C=0.05) | **0.7080** | **0.7156** | **0.7347** | **0.7250** | 0.7653 | 0.7665 | 0.1968 | 0.8800 | 0.8350 | 1.679× |
| SoftVote LR+CB (0.70/0.30) | 0.7020 | 0.7128 | 0.7223 | 0.7175 | 0.7650 | 0.7646 | 0.1970 | **0.8900** | 0.8325 | **1.699×** |
| Weighted LR+CB+XGB | 0.7040 | 0.7147 | 0.7242 | 0.7194 | 0.7648 | 0.7651 | 0.1972 | **0.8900** | 0.8325 | **1.699×** |
| SoftVote LR+GB (0.70/0.30) | 0.7030 | 0.7129 | 0.7252 | 0.7190 | 0.7642 | 0.7649 | 0.1975 | 0.8700 | 0.8350 | 1.660× |
| Stacking (LR+CB+XGB -> LR) | 0.7025 | 0.7123 | 0.7252 | 0.7187 | 0.7633 | 0.7627 | 0.1978 | 0.8800 | 0.8325 | 1.679× |
| Tuned CatBoost (OHE) | 0.6975 | 0.7100 | 0.7147 | 0.7123 | 0.7560 | 0.7533 | 0.2009 | 0.8350 | 0.8175 | 1.594× |

- **Process Memory**: `65.3 MB` RSS (even with CatBoost + XGBoost imported during experiments; production with `scikit-learn` alone is even smaller).

---

## 4. Final Practical Recommendation

**Recommended Production Model:** **`Spline LogisticRegression` (`SplineTransformer` + `LogisticRegression(C=0.05)`)**

1. **Best Overall Ranking & Calibration**: Highest CV ROC-AUC (`0.7727 ± 0.0252`), highest CV PR-AUC (`0.7934`), lowest CV Brier (`0.1938`), and highest untouched `seed=7777` ROC-AUC (`0.7668`), PR-AUC (`0.7677`), Brier (`0.1964`), and Precision@20% (`84.75%`).
2. **Zero Extra Dependencies**: Uses `SplineTransformer` + `LogisticRegression` built directly into `scikit-learn` (no `catboost` or `xgboost` wheels required in production `requirements.txt`, keeping Render free-tier memory & build times minimal).
3. **10× Faster Inference & Exact Explainability**: `6.798 ms` single-request latency (vs `67.47 ms` Random Forest), with exact closed-form additive log-odds feature attributions grouped back to the 5 original features.
