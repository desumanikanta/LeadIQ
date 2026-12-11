# LeadIQ · Interview Preparation Guide (32 Q&As)

## Codebase Walkthrough (Plain-Language Summary)
- `scripts/generate_dataset.py`: Creates 2,000 synthetic student enquiries (`data/student_enquiries.csv`) using a fixed random seed and probabilistic log-odds sampling.
- `scripts/run_eda.py`: Checks shape, nulls, duplicates, and saves 6 exploratory charts to `reports/figures/`.
- `scripts/train_model.py`: Splits data 80/20 stratified, runs 5-fold CV on training data to compare Logistic Regression and Random Forest, saves the best pipeline to `models/lead_scoring_model.joblib`, and plots confusion matrix + calibration curve.
- `scripts/evaluate_model.py`: Evaluates the saved model on 30 independent test cases (`data/evaluation_cases.csv`), benchmarks latency/throughput, and writes `reports/metrics.json`.
- `app/main.py` & `app/schemas.py`: FastAPI REST server with Pydantic validation, startup model loading, structured logging, and error handling.
- `app/services/predictor.py` & `app/services/explainer.py`: Converts model probabilities into `0–100` scores, assigns Hot/Warm/Cold categories, and computes exact grouped feature contributions for the top 3 reasons.
- `dashboard/streamlit_app.py`: Light-themed SaaS dashboard consuming FastAPI endpoints for single/batch scoring, lead filtering, Plotly analytics, and model diagnostics.

---

## 32 Technical Interview Questions & Answers

1. **Why did you frame lead scoring as binary classification rather than regression?**
   Because the ground-truth outcome (`outcome`) is binary: either the student joined (`1`) or did not (`0`). Classification with probability outputs (`predict_proba`) naturally models enrollment probability in `[0, 1]`, which we scale by `100` to produce the `0–100` lead score.

2. **Why did you compare Logistic Regression and Random Forest?**
   Logistic Regression is linear, fast, interpretable, and well-calibrated for additive log-odds relationships, while Random Forest captures non-linear interactions (like response time × follow-ups). Comparing both via 5-fold CV lets data—not guesswork—decide which generalizes better.

3. **How did you prevent data leakage during model selection?**
   We performed an 80/20 stratified split first and ran 5-fold cross-validation strictly on the 80% training split. The 20% holdout test set was never used for hyperparameter or model selection. We also excluded any post-enrollment fields so only features known at enquiry time are used.

4. **How does your synthetic dataset avoid artificially inflated accuracy?**
   Instead of deterministic `if/else` rules, `generate_dataset.py` sums feature effects in log-odds space and adds Gaussian noise (`σ = 0.65`) before sampling `outcome` from a Bernoulli distribution. That creates realistic overlap between joined and non-joined leads.

5. **Why use `OneHotEncoder(handle_unknown="ignore")`?**
   In production, a new course (e.g., `"Cloud Computing"`) or new ad channel (`"LinkedIn"`) might arrive. Without `handle_unknown="ignore"`, the API would crash with a `ValueError`. With it, unseen categories map to all-zero indicator columns and our API logs a helpful warning.

6. **Why did you put preprocessing inside a Scikit-learn `Pipeline` and `ColumnTransformer`?**
   Fitting `OneHotEncoder` and `StandardScaler` inside a `Pipeline` guarantees that scaling parameters (mean/std) and category vocabularies are learned only from training folds during CV and applied identically during inference—preventing train-test skew and data leakage.

7. **How is the Lead Score calculated?**
   `Lead Score = round(Predicted Probability × 100)`, clamped to `[0, 100]`.

8. **Are the 80–100 (Hot), 50–79 (Warm), and 0–49 (Cold) thresholds scientifically optimal?**
   No—they are explicit **business assumptions** documented in `.env.example` and `README.md`. In production, thresholds should be tuned to counselor daily call capacity (e.g., top-K capacity or Precision@K).

9. **How do you generate the top 3 reasons behind each prediction?**
   In `app/services/explainer.py`, for Logistic Regression we compute `(x_transformed - train_mean) * coef` for exact log-odds contributions relative to an average enquiry. For Random Forest, we use `shap.TreeExplainer`. We then sum one-hot column contributions back to their original feature name (`course`, `source`, `location`, `response_time_hours`, `number_of_followups`) and rank by absolute magnitude.

10. **Why group one-hot encoded contributions back into original feature names?**
    Without grouping, `"course_AI/ML"` and `"course_Digital Marketing"` could appear as separate reasons, confusing counselors. Grouping ensures each of the top 3 reasons corresponds to a distinct, actionable business attribute.

11. **Why include both positive and negative reasons?**
    A Warm or Cold lead needs to know *what dragged the score down* (e.g., `"Delayed response time (24.0 hrs) reduced conversion probability"`), not just positive traits, so counselors know how to intervene.

12. **In coaching admissions, which metric matters more: Precision or Recall?**
    Both matter, but **Recall** is slightly more critical for Hot/Warm prioritization because missing a ready-to-enroll student (False Negative) loses full tuition revenue, whereas a False Positive costs one short follow-up call. However, if counselors are overwhelmed, **Precision** protects their time.

13. **What is ROC-AUC and why did you use it for model selection?**
    ROC-AUC measures ranking quality across all probability thresholds—the probability that a randomly chosen enrolled student scores higher than a non-enrolled student. Since lead scoring is fundamentally a *ranking/prioritization* problem, ROC-AUC is ideal.

14. **What is probability calibration and why check it?**
    A model can rank leads well (high ROC-AUC) while outputting poorly scaled probabilities (e.g., predicting 0.90 when true conversion is 0.65). Since `Lead Score = Probability × 100`, we check the **Brier score** and **calibration curve** to ensure predicted probabilities match observed conversion rates.

15. **How does `app/main.py` load the model efficiently?**
    Using FastAPI's `lifespan` context manager, `load_predictor()` loads `models/lead_scoring_model.joblib` once at server startup rather than reloading from disk on every `/predict` request.

16. **How do you validate API inputs and handle bad data?**
    Pydantic schemas (`EnquiryInput`, `BatchEnquiryRequest`) enforce required fields, types, and numeric bounds (`response_time_hours` in `0..720`, `number_of_followups` in `0..50`), returning clean `422` responses without leaking internal stack traces.

17. **How does `/predict/batch` protect the server from overload?**
    `BatchEnquiryRequest` requires `min_length=1` (rejecting empty batches with `422`), and `app/main.py` enforces `settings.max_batch_size` (default `500`), returning `400` if exceeded.

18. **Why does the Streamlit dashboard call FastAPI instead of loading the `.joblib` file directly?**
    Decoupling UI from inference ensures a single source of truth for validation, scoring thresholds, and logging—allowing mobile apps, CRMs, or WhatsApp bots to reuse the exact same API.

19. **Why is external LLM API cost $0.00 per 100 requests?**
    Because both scoring and natural-language reason generation run locally using Scikit-learn and deterministic contribution templates—no external LLM API calls are made.

20. **Does $0.00 LLM cost mean hosting is completely free?**
    No. Compute, memory, and bandwidth still have infrastructure costs. We separate `$0.00` external API cost from estimated CPU hosting cost (e.g., ~$7/month starter container) in `reports/metrics.json` and `evaluation_report.md`.

21. **How would class imbalance change with real coaching data?**
    Real top-of-funnel ad leads often convert at 10–25% rather than ~50–60%. With real data, we would evaluate Precision-Recall AUC (PR-AUC), tune decision thresholds or `class_weight="balanced"`, and verify probability calibration.

22. **What is temporal validation and why does it matter in real life?**
    Random 80/20 splits mix past and future enquiries. In production, exam seasons (e.g., post-board results) shift conversion behavior, so we should train on earlier months and validate on the most recent month (time-based split).

23. **How could counselor assignment create bias or confounding?**
    If senior counselors always handle Walk-ins and junior counselors handle Instagram leads, the model may attribute counselor skill to the `source` feature. Real deployments should log counselor ID/experience as features or run randomized audits.

24. **What is a feedback loop in lead scoring?**
    If counselors stop calling Cold leads because the model scored them low, those leads will never convert—reinforcing the model's belief that Cold leads have 0% conversion. Periodically scoring/calling a small random sample prevents this.

25. **How would you handle missing values in real CRM exports?**
    Real CRMs often have missing `response_time_hours` or `location`. We would add `SimpleImputer(strategy="median", add_indicator=True)` for numeric features and `SimpleImputer(strategy="constant", fill_value="Missing")` for categoricals inside `ColumnTransformer`.

26. **Why use `StandardScaler` on numeric features when Random Forest doesn't need it?**
    Random Forest is scale-invariant, but Logistic Regression uses L2 regularization (`C=1.0`), which penalizes coefficients unevenly if `response_time_hours` (`0–720`) and `number_of_followups` (`0–8`) are on different scales.

27. **How do you ensure secrets are never leaked to GitHub?**
    All config lives in `.env` (listed in `.gitignore`), while `.env.example` provides safe template keys with no real credentials.

28. **What happens if an unhandled exception occurs in FastAPI?**
    Our global `@app.exception_handler(Exception)` logs the full traceback server-side and returns a generic `500` JSON message (`"An internal server error occurred."`) so internal paths or stack traces are never exposed.

29. **How is the project tested?**
    `pytest` runs three dedicated test modules: `test_model.py` (dataset contract, score boundaries, monotonicity, 30-case eval accuracy), `test_api.py` (health, single/batch predict, metrics), and `test_validation.py` (missing fields, bad types, negative values, unseen categories, empty/oversized batches).

30. **How is the app containerized for deployment?**
    `Dockerfile` packages Python 3.11 + dependencies, and `docker-compose.yml` runs `api` (port 8000) and `dashboard` (port 8501) with `BACKEND_URL=http://api:8000` injected via environment variables.

31. **What PII/privacy changes are needed for real student data?**
    Real enquiries contain names, phone numbers, and emails. Those PII fields must be stripped/hashed before model training, encrypted at rest, and excluded from logs and error messages.

32. **What are the top 3 future improvements you would build next?**
    1) PostgreSQL/SQLite persistence for live CRM lead tracking; 2) Scheduled retraining + data-drift monitoring (PSI/KS tests); 3) A/B testing lead-routing thresholds against actual enrollment revenue.
