# LeadIQ · 3–5 Minute Demo Video Script (Task AI-C)

> **Target Length:** ~4 minutes | **Tone:** Clear, confident, fresher AI/ML engineer explaining real engineering choices.

---

### 1. Introduction & Problem Statement (0:00 – 0:35)
- "Hi, I'm [Your Name], and this is **LeadIQ** — my submission for **4ARKS Task AI-C: Lead Scoring for Coaching Institute Enquiries**."
- "Coaching institutes receive hundreds of enquiries daily across Walk-ins, Referrals, Instagram, and Google Ads. Counselors can't call everyone immediately, so high-intent leads often go cold."
- "LeadIQ solves this by predicting each student's enrollment probability, converting it into a 0–100 lead score, explaining the top 3 reasons behind the score, and recommending the next action."

### 2. Synthetic Dataset Generation (0:35 – 1:10)
- Show `scripts/generate_dataset.py`.
- "Since we must never use real student PII, I built a reproducible generator with a fixed seed (`42`) that creates **2,000 synthetic enquiries** with 6 courses, 6 sources, 6 locations, `response_time_hours`, and `number_of_followups`."
- "Instead of hardcoding rules, outcomes are sampled from a probabilistic log-odds model with Gaussian noise—so Walk-ins and Referrals convert higher, fast response times help, and excessive follow-ups show diminishing returns without creating fake 100% predictability."

### 3. Model Training & Selection (1:10 – 1:55)
- Show `scripts/train_model.py` and `reports/figures/`.
- "I used a `ColumnTransformer` with `OneHotEncoder(handle_unknown='ignore')` and `StandardScaler` inside a Scikit-learn `Pipeline`."
- "On a stratified 80/20 split, I compared **Logistic Regression** and **Random Forest** using 5-fold Stratified Cross-Validation on the training set only—keeping the 20% test set completely independent."
- "Highlight the actual measured Accuracy, Precision, Recall, F1, ROC-AUC, and calibration curve."

### 4. Lead Scoring & Explainability (1:55 – 2:30)
- Show `app/services/predictor.py` and `app/services/explainer.py`.
- "Lead Score is `Predicted Probability × 100`. Thresholds map 80–100 to **Hot (Call today)**, 50–79 to **Warm (Send fee details)**, and 0–49 to **Cold (Follow up in 3 days)**."
- "For explainability, `explainer.py` computes exact log-odds contributions (for Logistic Regression) or SHAP values (for Random Forest), groups one-hot columns back to their original feature names, and returns the top 3 positive or negative drivers."

### 5. FastAPI & Swagger Demonstration (2:30 – 3:10)
- Open `http://127.0.0.1:8000/docs`.
- Demonstrate `GET /health`, `POST /predict` with a Referral AI/ML lead, and `POST /predict` with a negative `response_time_hours` to show Pydantic `422` validation.
- Show `POST /predict/batch` and `GET /model/metrics`.

### 6. Streamlit Aurora AI Dashboard Demonstration (3:10 – 3:55)
- Open `http://127.0.0.1:8501`.
- Walk through the floating glass sidebar (`Overview`, `Score a Lead`, `Lead Management`, `Analytics`, `Model Performance`) and Light/Dark theme toggle:
  1. **Overview**: Hero banner, 4 unique KPI cards, Lead Priority Donut, Interactive Conversion Funnel, and Priority Call Queue.
  2. **Score a Lead**: Select source pills, course, location, response time, and follow-ups -> click **Analyze Lead** -> show the full-circle violet-to-cyan SVG radial gauge, Hot/Warm/Cold badge, Top 3 SHAP reasons, and SHAP contribution bars.
  3. **Lead Management**: Show search, filters, sorted `ProgressColumn` table, `@st.dialog` Lead Detail modal, and Batch CSV upload/export.
  4. **Analytics** & **Model Performance**: Show the 7 Plotly charts, 400-row holdout metrics vs. 30-case scenario sanity check, ROC curve, Confusion Matrix, and `$0.00` LLM cost.

### 7. Evaluation, Cost & Real-World Changes (3:55 – 4:30)
- "On our 30-case independent evaluation set and `pytest` suite, all checks pass."
- "Because inference runs locally with Scikit-learn, external LLM API cost is **$0.00 per 100 requests**, with sub-millisecond average latency."
- "With real coaching data, we'd expect lower base conversion rates (class imbalance), missing CRM entries, counselor-skill confounding, and exam-season drift—requiring probability recalibration and periodic retraining. Thank you!"
