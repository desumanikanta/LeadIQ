# LeadIQ — AI-Powered Lead Intelligence

**Predict smarter. Prioritize better. Convert faster.**

LeadIQ is an explainable machine learning application that helps coaching institutes identify high-potential student enquiries, prioritize outreach and make data-driven enrollment decisions.

The system predicts enrollment probability, generates a lead score between 0 and 100, explains the factors influencing each prediction and recommends the next best action.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-13%2F13%20Passed-success)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-8B5CF6)

---

## Overview

Coaching institutes receive enquiries from multiple channels, but manually identifying students who are likely to enroll can be inefficient.

LeadIQ addresses this problem by combining predictive machine learning, explainable AI and an interactive lead management dashboard.

### Key Capabilities

- Predict student enrollment probability.
- Generate an intelligent lead score from 0–100.
- Explain the top three factors influencing each prediction.
- Recommend personalized follow-up actions.
- Score multiple enquiries through CSV uploads.
- Explore enrollment patterns through interactive analytics.
- Monitor model performance and prediction reliability.

---

## Application Preview

### Overview Dashboard

![Overview](reports/figures/aurora_overview.png)

### Intelligent Lead Scoring

![Lead Scoring](reports/figures/aurora_score_lead.png)

### Lead Management

![Lead Management](reports/figures/aurora_lead_management.png)

### Analytics

![Analytics](reports/figures/aurora_analytics.png)

### Model Performance

![Model Performance](reports/figures/aurora_model_performance.png)

---

## How It Works

1. A student enquiry is submitted through the dashboard or REST API.
2. Input features are validated and preprocessed.
3. The trained Random Forest model predicts enrollment probability.
4. The probability is converted into a lead score.
5. SHAP identifies the most influential prediction factors.
6. A business-rule engine recommends the next best action.

### Lead Prioritization

| Lead Score | Priority | Recommended Action |
|---|---|---|
| 80–100 | Hot | Call today |
| 50–79 | Warm | Send fee details |
| 0–49 | Cold | Follow up in 3 days |

Thresholds are configurable based on business requirements.

---

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Data Generation] --> B[Student Enquiry Dataset]
    B --> C[Data Preprocessing and EDA]
    C --> D[Model Training and Cross Validation]
    D --> E[Random Forest Model]
    D --> F[Model Evaluation]
    E --> G[FastAPI Backend]
    F --> G
    G --> H[SHAP Explainability]
    G --> I[Lead Scoring and Recommendations]
    H --> J[Streamlit Dashboard]
    I --> J
```

---

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python 3.11 |
| Machine Learning | Scikit-learn |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit, Custom CSS, SVG |
| Visualization | Plotly, Matplotlib, Seaborn |
| Testing | Pytest, HTTPX |
| Deployment | Docker, Render, Streamlit Community Cloud |

---

## Dataset

The project uses a reproducible synthetic dataset containing 2,000 student enquiries.

The dataset is generated using a probabilistic log-odds model with Gaussian noise and a fixed random seed.

| Feature | Description |
|---|---|
| Course | Course requested by the student |
| Source | Enquiry acquisition channel |
| Response Time | Time taken to respond |
| Follow-ups | Number of follow-up interactions |
| Location | Student location |
| Outcome | Whether the student enrolled |

### Dataset Summary

| Metric | Value |
|---|---:|
| Total enquiries | 2,000 |
| Enrolled | 1,085 |
| Not enrolled | 915 |
| Enrollment rate | 54.25% |
| Training records | 1,600 |
| Holdout test records | 400 |
| Random seed | 42 |

All records are synthetic and contain no real student personally identifiable information.

---

## Machine Learning Approach

Two classification models were evaluated:

- Logistic Regression
- Random
