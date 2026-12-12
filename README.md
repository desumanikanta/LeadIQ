
# LeadIQ — Intelligent Student Enquiry Scoring System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)
![Tests](https://img.shields.io/badge/Tests-14%2F14%20Passed-brightgreen)
![Deployment](https://img.shields.io/badge/Deployment-Live-brightgreen)
![Models](https://img.shields.io/badge/Models%20Evaluated-15-purple)

**4ARKS AI/ML Engineer Intern Take-Home Assignment | Task AI-C**

LeadIQ is an end-to-end machine learning application designed to help coaching institutes identify high-potential student enquiries, prioritize counselor outreach, and make data-driven enrollment decisions.

The system predicts enrollment probability, generates a **0–100 Lead Score**, provides **three explainable feature-level reasons**, and recommends the next best action.

---

## Live Application

| Service | Link |
|---|---|
| Interactive Dashboard | [Launch LeadIQ](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/) |
| FastAPI Backend | [Backend API](https://leadiq-api.onrender.com) |
| Swagger Documentation | [API Documentation](https://leadiq-api.onrender.com/docs) |
| Health Check | [API Health](https://leadiq-api.onrender.com/health) |
| Evaluation Report | [View Report](reports/evaluation_report.md) |
| Optimization Report | [View Experiments](reports/model_optimization_report.md) |
| Final Model Comparison | [View Final Experiments](reports/final_controlled_report.md) |

> The backend is hosted on Render's free tier. Initial requests after inactivity may experience cold-start delays.

---

## Project Highlights

| Metric | Result |
|---|---:|
| Original Synthetic Enquiries | 2,000 |
| Model Variants Evaluated | 15 |
| Selected Model | Spline Logistic Regression |
| Cross-Validation Accuracy | 71.44% |
| Independent Confirmation Accuracy | 70.30% |
| Independent ROC-AUC | 0.7668 |
| Precision@Top 10% | 87.50% |
| Precision@Top 20% | 84.75% |
| Complete Prediction Latency | 38.307 ms |
| Automated Tests | 14/14 Passed |
| External LLM API Cost | $0.00 |

All evaluation datasets are synthetic and contain no real student personal information.

---

## Problem Statement

Coaching institutes receive enquiries from multiple channels, including social media, referrals and walk-ins.

Treating every enquiry equally can result in:

- Delayed responses to high-potential students.
- Inefficient allocation of counselor time.
- Missed enrollment opportunities.
- Inconsistent follow-up decisions.

LeadIQ addresses these challenges through predictive lead scoring, explainable recommendations and an interactive lead management dashboard.

---

## Key Features

- Reproducible synthetic dataset generation.
- Automated exploratory data analysis.
- Comparison of 15 machine learning model variants.
- Hyperparameter optimization and feature engineering.
- Explainable enrollment probability predictions.
- Lead scores ranging from 0 to 100.
- Three feature-level prediction reasons.
- Automated next-action recommendations.
- Single and batch prediction APIs.
- Interactive lead management dashboard.
- CSV-based batch scoring.
- Model performance and ranking analytics.
- Input validation and structured logging.
- Light and dark dashboard themes.
- Cloud deployment and release rollback support.

---

## Dashboard Preview

### Overview

![LeadIQ Overview](reports/figures/aurora_overview.png)

### Score a Lead

![Lead Scoring](reports/figures/aurora_score_lead.png)

### Lead Management

![Lead Management](reports/figures/aurora_lead_management.png)

### Analytics

![Analytics](reports/figures/aurora_analytics.png)

### Model Performance

![Model Performance](reports/figures/aurora_model_performance.png)

### 15-Model Comparison

![Model Comparison](reports/figures/aurora_model_comparison_15.png)

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Experimentation | XGBoost, LightGBM, CatBoost |
| Feature Engineering | SplineTransformer, OneHotEncoder, StandardScaler |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Visualization | Plotly |
| Model Serialization | Joblib |
| Testing | Pytest |
| Deployment | Render, Streamlit Community Cloud |
| Version Control | Git, GitHub |

The selected production model does not require additional gradient boosting libraries.

---

## System Architecture

```mermaid
flowchart TD
    A["Synthetic Dataset Generation"] --> B["Student Enquiries CSV"]
    B --> C["Exploratory Data Analysis"]
    B --> D["Data Preprocessing"]
    D --> E["Feature Engineering"]
    E --> F["Model Training and Optimization"]
    F --> G["Model Evaluation"]
    F --> H["Serialized Production Model"]
    G --> I["Evaluation Reports"]
    H --> J["FastAPI Backend"]
    I --> J
    J --> K["Prediction Engine"]
    K --> L["Lead Score"]
    K --> M["Feature-Level Explanations"]
    K --> N["Next Best Action"]
    L --> O["Streamlit Dashboard"]
    M --> O
    N --> O
```

---

## Dataset

The original dataset contains 2,000 synthetic student enquiries generated using a reproducible probabilistic log-odds process.

### Dataset Schema

| Feature | Description |
|---|---|
| enquiry_id | Unique enquiry identifier |
| course | Course requested by the student |
| source | Enquiry acquisition channel |
| response_time_hours | Time taken to respond |
| number_of_followups | Number of completed follow-ups |
| location | Student location |
| outcome | Joined or not joined |

### Dataset Characteristics

- Total records: 2,000
- Joined: 1,085
- Not joined: 915
- Positive class rate: 54.25%
- Missing values: 0
- Duplicate records: 0
- Random seed: 42

### Synthetic Data Generation

The dataset generation process simulates relationships between enrollment probability and enquiry characteristics.

Gaussian noise is introduced into the underlying log-odds function before sampling enrollment outcomes.

This prevents the dataset from becoming artificially deterministic and reflects the uncertainty involved in student enrollment decisions.

No real student records or personally identifiable information are used.

---

## Feature Engineering

The production pipeline incorporates:

- Log-transformed response time.
- Response-time regime indicators.
- Follow-up regime indicators.
- Source and course interactions.
- One-hot encoding of categorical features.
- Standardization of numerical features.
- Nonlinear spline transformations.

All preprocessing is integrated into the serialized machine learning pipeline.

Only information available at the defined prediction time is intended to be used.

---

## Model Development

The project initially used Random Forest as its production baseline.

Subsequent optimization included:

1. Exploratory data analysis.
2. Stratified train-test splitting.
3. Five-fold stratified cross-validation.
4. Comparison of multiple classification algorithms.
5. Hyperparameter tuning.
6. Domain-specific feature engineering.
7. Probability calibration analysis.
8. Ensemble and stacking experiments.
9. Independent synthetic confirmation datasets.
10. Ranking, latency and memory evaluation.

### Models Evaluated

| No. | Model |
|---:|---|
| 1 | Logistic Regression |
| 2 | Random Forest |
| 3 | Extra Trees |
| 4 | Gradient Boosting |
| 5 | XGBoost |
| 6 | LightGBM |
| 7 | CatBoost |
| 8 | HistGradientBoosting |
| 9 | Optimized Logistic Regression |
| 10 | Tuned CatBoost |
| 11 | Spline Logistic Regression |
| 12 | Logistic Regression + CatBoost |
| 13 | Logistic Regression + Gradient Boosting |
| 14 | Logistic Regression + CatBoost + XGBoost |
| 15 | Stacking Ensemble |

---

## Model Comparison

### Cross-Validation and Independent Confirmation

Cross-validation was performed on 1,600 training records.

The final confirmation dataset contains 2,000 independently generated synthetic enquiries using seed 7777.

| Model | CV Accuracy | CV ROC-AUC | Confirmation Accuracy | Confirmation ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 67.13% | 0.7286 | N/A | N/A |
| Random Forest | 69.63% | 0.7581 | 69.10% | 0.7534 |
| Extra Trees | 67.31% | 0.7317 | N/A | N/A |
| Gradient Boosting | 70.56% | 0.7557 | N/A | N/A |
| XGBoost | 69.94% | 0.7584 | N/A | N/A |
| LightGBM | 68.63% | 0.7415 | N/A | N/A |
| CatBoost | 70.13% | 0.7620 | N/A | N/A |
| HistGradientBoosting | 68.44% | 0.7394 | N/A | N/A |
| Optimized Logistic Regression | 71.25% | 0.7708 | **70.80%** | 0.7653 |
| Tuned CatBoost | 70.81% | 0.7661 | 69.75% | 0.7560 |
| **Spline Logistic Regression** | **71.44%** | **0.7727** | **70.30%** | **0.7668** |
| LR + CatBoost | 71.13% | 0.7716 | 70.20% | 0.7650 |
| LR + Gradient Boosting | 71.44% | 0.7725 | 70.30% | 0.7642 |
| LR + CatBoost + XGBoost | 71.19% | 0.7719 | 70.40% | 0.7648 |
| Stacking Ensemble | **71.75%** | 0.7707 | 70.25% | 0.7633 |

N/A indicates that a metric was not measured for that model on the corresponding dataset.

Baseline and optimized CV results come from different experiment stages. Full experiment configurations and results are available in the reports directory.

---

## Selected Production Model

### Spline Logistic Regression

The final production model uses:

```python
SplineTransformer(n_knots=5, degree=3)
OneHotEncoder(handle_unknown="ignore")
StandardScaler()
LogisticRegression(C=0.05)
```

Spline transformations allow Logistic Regression to capture nonlinear relationships while retaining an additive log-odds structure.

### Why This Model Was Selected

- Highest reported cross-validation ROC-AUC.
- Strong independent confirmation ranking performance.
- Better probability calibration than the Random Forest baseline.
- Effective prioritization of high-potential leads.
- Mathematically exact additive log-odds attribution.
- Low computational overhead.
- No additional production dependencies.

Although regular Logistic Regression achieved slightly higher confirmation accuracy, Spline Logistic Regression was selected using cross-validation before evaluating the final confirmation dataset.

The selection prioritizes ranking, calibration, explainability and deployment efficiency rather than accuracy alone.

---

## Final Evaluation Results

### Production Model Performance

| Metric | Original Holdout (400) | Confirmation (2,000) |
|---|---:|---:|
| Accuracy | 68.25% | 70.30% |
| Precision | 72.73% | 71.10% |
| Recall | 66.36% | 73.00% |
| F1-Score | 69.40% | 72.03% |
| ROC-AUC | 0.7583 | 0.7668 |
| PR-AUC | 0.7945 | 0.7677 |
| Brier Score | 0.1988 | 0.1964 |
| Precision@10% | 95.00% | 87.50% |
| Precision@20% | 87.50% | 84.75% |
| Lift@10% | 1.751x | 1.670x |

The original holdout was examined during earlier experiments. The seed-7777 dataset was generated after the final model selection.

### Baseline vs. Final Model

Both models evaluated on the same seed-7777 confirmation dataset:

| Metric | Random Forest | Spline Logistic Regression |
|---|---:|---:|
| Accuracy | 69.10% | **70.30%** |
| Precision | 70.21% | **71.10%** |
| Recall | 71.47% | **73.00%** |
| F1-Score | 70.83% | **72.03%** |
| ROC-AUC | 0.7534 | **0.7668** |
| Brier Score | 0.2027 | **0.1964** |
| Precision@10% | 85.50% | **87.50%** |
| Precision@20% | 81.75% | **84.75%** |

### Curated Scenario Testing

The application correctly classified all 30 curated evaluation scenarios.

**Result: 30/30 passed.**

These scenarios are functional sanity checks and are not representative estimates of real-world generalization accuracy.

---

## Lead Scoring Logic

The lead score is calculated from the predicted enrollment probability.

```text
Lead Score = Round(Enrollment Probability × 100)
```

| Lead Score | Category | Recommended Action |
|---|---|---|
| 80–100 | Hot | Call today |
| 50–79 | Warm | Send fee details |
| 0–49 | Cold | Follow up in 3 days |

These thresholds are prototype business assumptions and should be validated with actual enrollment data and counselor capacity.

---

## Explainable AI

LeadIQ uses additive log-odds attribution to explain individual predictions.

The transformed feature contributions are calculated as:

```text
Contribution = (Transformed Feature - Reference Feature) × Coefficient
```

The explanation engine aggregates contributions from:

- Spline basis features.
- One-hot encoded categories.
- Binary regime indicators.
- Engineered interaction features.

Interaction contributions are allocated equally between their associated original features.

The system returns the three most influential original features as understandable reasons.

The attribution is exact relative to the selected transformed reference baseline in log-odds space. It does not imply causal relationships.

---

## REST API

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | API information |
| GET | /health | Service and model health |
| POST | /predict | Score a single enquiry |
| POST | /predict/batch | Score multiple enquiries |
| GET | /enquiries | Retrieve scored enquiries |
| GET | /model/metrics | Retrieve evaluation metrics |
| GET | /docs | Interactive Swagger documentation |

### Example Prediction Request

```bash
curl -X POST "https://leadiq-api.onrender.com/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "enquiry_id": "LEAD-001",
    "course": "Python",
    "source": "Referral",
    "response_time_hours": 0.5,
    "number_of_followups": 4,
    "location": "Hyderabad"
  }'
```

The API returns:

- Lead score.
- Conversion probability.
- Lead category.
- Three feature-level reasons.
- Recommended next action.
- Validation warnings, where applicable.

Actual predictions depend on the submitted enquiry characteristics.

---

## Installation

### Prerequisites

- Python 3.11
- Git
- pip

### Clone the Repository

```bash
git clone https://github.com/desumanikanta/LeadIQ.git
cd LeadIQ
```

### Windows Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

### Linux / macOS Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Generate Dataset and Train Model

```bash
python -m scripts.generate_dataset
python -m scripts.run_eda
python -m scripts.train_model
python -m scripts.evaluate_model
```

### Start Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Start Frontend

Open a separate terminal:

```bash
streamlit run dashboard/streamlit_app.py --server.port 8501
```

### Local URLs

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| Backend | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |

---

## Project Structure

```text
LeadIQ/
├── app/
│   ├── main.py
│   └── services/
│       ├── features.py
│       ├── predictor.py
│       └── explainer.py
├── dashboard/
│   ├── streamlit_app.py
│   ├── components.py
│   └── styles.py
├── data/
│   ├── student_enquiries.csv
│   └── evaluation_cases.csv
├── models/
│   └── lead_scoring_model.joblib
├── scripts/
│   ├── generate_dataset.py
│   ├── run_eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── optimize_experiments.py
│   └── final_controlled_experiments.py
├── reports/
│   ├── figures/
│   ├── metrics.json
│   ├── evaluation_report.md
│   ├── optimization_results.json
│   ├── model_optimization_report.md
│   ├── final_controlled_results.json
│   └── final_controlled_report.md
├── docs/
│   └── architecture.md
├── tests/
├── .streamlit/
├── .env.example
├── .gitignore
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── render.yaml
└── README.md
```

---

## Testing

Run the automated test suite:

```bash
pytest -v
```

### Test Results

**14/14 automated tests passed.**

Testing covers model predictions, input validation, preprocessing, API functionality and additive log-odds explanation correctness.

All five dashboard pages were also verified locally through browser-based testing.

---

## Performance and Cost

| Metric | Measured Result |
|---|---:|
| Model-only Prediction Latency | 9.977 ms |
| Complete Predictor Latency | 38.307 ms |
| Estimated Sequential Predictor Throughput | 26.1 requests/sec |
| Full Process RSS | 150.38 MB |
| Peak Process Memory | 154.44 MB |
| External LLM Cost per 100 Requests | $0.00 |

Performance measurements were obtained using a warmed local benchmark.

Complete predictor latency includes preprocessing, inference, explanations and response construction. It excludes cloud network latency and cold starts.

### Infrastructure Cost

The prototype uses Render and Streamlit Community Cloud free-tier hosting.

There are no external LLM API calls during inference.

For paid infrastructure, an illustrative $7/month hosting plan processing 100,000 requests per month would cost approximately:

```text
Cost per 100 requests = ($7 / 100,000) × 100
                      = $0.007
```

Actual infrastructure costs depend on traffic, hosting plans and availability requirements.

---

## Deployment

### Backend

- Platform: Render
- Runtime: Python 3.11.9
- Framework: FastAPI
- Health check: `/health`
- Configuration: `render.yaml`

### Frontend

- Platform: Streamlit Community Cloud
- Entry point: `dashboard/streamlit_app.py`
- Backend configuration:

```toml
BACKEND_URL = "https://leadiq-api.onrender.com"
```

### Rollback Strategy

The previous Random Forest release is preserved using the Git tag:

```text
v1.0-rf-baseline
```

The complete tagged release can be restored and redeployed if required.

Rollback restores the model, preprocessing, predictor, explainer and associated application code together.

---

## Security and Data Privacy

- Synthetic data only.
- No real student personal information.
- Pydantic input validation.
- Batch request limits.
- Structured application logging.
- Environment-based configuration.
- Secrets excluded from version control.
- No external LLM dependency.

This application is a demonstration prototype. Production use would require authentication, authorization, rate limiting, privacy controls and monitoring.

---

## Business Assumptions

- Historical enquiry behavior can provide useful enrollment signals.
- Response time and follow-up count are measured at scoring time.
- Lead scores support counselor decisions rather than replacing them.
- Hot, Warm and Cold thresholds are configurable business rules.
- Recommended actions are suggestions, not automatically executed communications.
- Predicted probabilities reflect the synthetic training distribution.

---

## Limitations

- The model is trained on synthetic data rather than real enrollment records.
- Synthetic label randomness limits achievable predictive performance.
- Important real-world factors such as affordability, course fees and student intent are unavailable.
- The original holdout has been examined during model development.
- Curated scenario results are not unbiased accuracy estimates.
- Independent synthetic confirmation does not establish real-world generalization.
- Feature attribution describes model behavior, not causality.
- Free-tier cloud hosting may introduce cold-start delays.

---

## Future Improvements

With access to real coaching institute data, the next steps would be:

1. Collect consented historical enquiry and enrollment records.
2. Define a consistent prediction-time snapshot.
3. Validate data quality and prevent temporal leakage.
4. Introduce additional relevant student engagement features.
5. Use time-based validation on actual enrollment outcomes.
6. Recalibrate predicted probabilities.
7. Optimize lead thresholds based on counselor capacity and conversion value.
8. Monitor model drift and prediction quality.
9. Integrate with CRM platforms.
10. Introduce automated retraining and production monitoring.

---

## Project Status

| Requirement | Status |
|---|---|
| Synthetic Dataset Generation | Completed |
| Exploratory Data Analysis | Completed |
| Machine Learning Pipeline | Completed |
| Model Optimization | Completed |
| Explainable Lead Scoring | Completed |
| Next Action Recommendation | Completed |
| REST API | Completed |
| Interactive Dashboard | Completed |
| 15-Model Comparison | Completed |
| Evaluation Report | Completed |
| Automated Testing | Completed |
| Cloud Deployment | Completed |

---

## Documentation

- [Evaluation Report](reports/evaluation_report.md)
- [Model Optimization Report](reports/model_optimization_report.md)
- [Final Controlled Experiments](reports/final_controlled_report.md)
- [System Architecture](docs/architecture.md)
- [Evaluation Metrics](reports/metrics.json)
- [Optimization Results](reports/optimization_results.json)
- [Final Experiment Results](reports/final_controlled_results.json)

---

## Author

**Manikanta Naveen Kumar Desu**

AI/ML & Generative AI Developer

- B.Tech — Electronics and Communication Engineering
- Former ML Data Associate at Amazon
- Interested in Machine Learning, Generative AI, Agentic AI and AI-powered applications.

[GitHub Profile](https://github.com/desumanikanta)

---

**LeadIQ — Turning student enquiries into actionable enrollment intelligence.**
