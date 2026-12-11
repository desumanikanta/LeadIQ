# LeadIQ · Model Evaluation & Cost Report (Task AI-C)

> **Important Note:** All metrics, charts, and examples in this report are based on **synthetic data** (`data/student_enquiries.csv`, n=2,000, and `data/evaluation_cases.csv`, n=30).

---

## 1. Model Selection & Training Methodology

- **Dataset**: 2,000 synthetic coaching institute enquiries (`Joined = 1,085 / 54.25%`, `Not Joined = 915 / 45.75%`), zero missing values, zero duplicates.
- **Train / Test Split**: Stratified 80/20 split (`1,600` training rows, `400` independent holdout test rows, `random_state=42`).
- **Preprocessing**: `ColumnTransformer` with `OneHotEncoder(handle_unknown="ignore")` for `course`, `source`, and `location`, and `StandardScaler` for `response_time_hours` and `number_of_followups`, wrapped inside a Scikit-learn `Pipeline` to prevent data leakage.
- **Model Selection**: 5-fold Stratified Cross-Validation on the 1,600-row training set only (test set kept strictly independent):

| Model | 5-Fold CV Accuracy | 5-Fold CV Precision | 5-Fold CV Recall | 5-Fold CV F1 | 5-Fold CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.6713 | 0.6885 | 0.7212 | 0.7036 | 0.7309 |
| **Random Forest (Selected)** | **0.6962** | **0.7174** | **0.7293** | **0.7229** | **0.7607** |

Random Forest was selected because it captures non-linear relationships (such as the inverted-U follow-up curve and step-wise response-time decay) better than a purely linear model.

---

## 2. Independent Holdout Test Set Results (n = 400)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Production)** | **0.6650** | **0.7219** | **0.6221** | **0.6683** | **0.7442** | **0.2070** |
| Logistic Regression | 0.6625 | 0.7050 | 0.6498 | 0.6763 | 0.7328 | 0.2087 |

**Confusion Matrix (Random Forest, Holdout n = 400):**
- True Negatives (`0 -> 0`): **131** | False Positives (`0 -> 1`): **52**
- False Negatives (`1 -> 0`): **82** | True Positives (`1 -> 1`): **135**

**Probability Calibration Assessment:**
- Random Forest achieved a Brier score of **0.2070** (slightly better than Logistic Regression's **0.2087**), and the calibration curve is saved in `reports/figures/calibration_curve.png`.

---

## 3. Independent 30-Case Evaluation Audit (`data/evaluation_cases.csv`)

Expected outcomes were assigned independently using domain logic before running the model, covering high/medium/low conversion scenarios, boundary values (`0.0` and `720.0` hours), and unseen categories (`Cloud Computing`, `LinkedIn`, `Kochi`):

- **Accuracy**: **1.0000** (30 / 30)
- **Precision**: **1.0000**
- **Recall**: **1.0000**
- **F1-Score**: **1.0000**
- **ROC-AUC**: **1.0000**
- **Confusion Matrix**: `[[13, 0], [0, 17]]`

### Selection Bias & Data Leakage Audit
- **Selection Bias Disclosure**: The 30 curated cases achieve 100% accuracy because they were intentionally authored as **clear, prototypical high/low/boundary scenarios** (e.g., `Referral + 0.5h + 3 follow-ups` vs. `Instagram + 36h + 0 follow-ups`) rather than randomly sampled from the noisy `σ = 0.65` data-generating process. Therefore, **100% is a directional sanity check, not general model accuracy**. Generalization performance is **66.50% accuracy / 0.7442 ROC-AUC** on the 400-row stratified holdout test split.
- **Data Leakage Check**: Confirmed **zero leakage** — the 80/20 stratified split (`random_state=42`) happens before 5-fold CV, `ColumnTransformer` (`OneHotEncoder` + `StandardScaler`) fits strictly inside the Scikit-learn `Pipeline` on training folds only, and no post-enrollment variables are included.

---

## 4. Cost & Performance Analysis (Per 100 Requests)

- **External LLM API Cost**: **$0.00 per 100 requests** (all scoring and SHAP explanations run locally with zero external LLM calls).
- **Measured Average Single-Request Latency**: **78.792 ms** (including SHAP TreeExplainer attribution).
- **Measured Throughput**: **12.7 requests/sec** (sequential single-process CPU).
- **Estimated Infrastructure Cost**: Assuming a $7/month starter CPU container (`~$0.0000027/sec`), 100 sequential requests (~7.88s total compute) cost approximately **$0.000021** in compute—confirming that while LLM API cost is zero, hosting/compute still carries a small baseline infrastructure cost.

---

## 5. What Would Change with Real Coaching Institute Data?

1. **Privacy & PII Handling**: Real enquiries include student names, phone numbers, and emails. All PII must be hashed or stripped prior to modeling and excluded from API logs.
2. **Data Quality & Missingness**: Counselors frequently omit follow-up counts or log response times inconsistently. Production pipelines require timestamp-derived response times and explicit missingness indicators.
3. **Class Imbalance**: Real top-of-funnel ad leads often convert at **10%–25%** rather than 54.25%. Thresholds and `class_weight` / calibration would need adjustment, and PR-AUC should supplement ROC-AUC.
4. **Probability Calibration**: With imbalanced real data, tree ensembles can push probabilities toward 0.5; isotonic or Platt scaling (`CalibratedClassifierCV`) should be verified against real enrollment rates.
5. **Fairness & Counselor Confounding**: If senior counselors handle Walk-ins while junior counselors handle Instagram leads, `source` becomes confounded with counselor skill.
6. **Temporal Validation & Model Drift**: Exam cycles (post-board/entrance results) cause seasonal shifts; evaluation should use time-based splits (train on past months, test on recent month) with ongoing PSI/drift monitoring.

---

## 6. Limitations & Future Improvements

- **Limitations**: Thresholds (`80` Hot / `50` Warm) are business assumptions; single-instance API lacks persistent database storage; synthetic data cannot capture human counseling rapport.
- **Future Improvements**: Add PostgreSQL persistence, automated weekly retraining with drift alerts, and randomized exploration on 5% of Cold leads to prevent feedback-loop bias.
