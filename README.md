
<div align="center">

# ◈ LeadIQ

### Intelligent Student Enquiry Scoring System

**Predict Enrollment · Explain Every Score · Prioritize the Next Action**

[![Live Demo](https://img.shields.io/badge/Launch%20Live%20Demo-6366F1?style=for-the-badge&logo=streamlit&logoColor=white)](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/)
[![API Docs](https://img.shields.io/badge/Explore%20API-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://leadiq-api.onrender.com/docs)
[![Evaluation](https://img.shields.io/badge/Evaluation%20Report-334155?style=for-the-badge&logo=readthedocs&logoColor=white)](reports/evaluation_report.md)

<br/>

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?style=flat-square&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Analytics-3F4F75?style=flat-square&logo=plotly)
![Tests](https://img.shields.io/badge/Tests-14%2F14-16A34A?style=flat-square)
![Models](https://img.shields.io/badge/Models-15-7C3AED?style=flat-square)
![Render](https://img.shields.io/badge/Render-Deployed-46E3B7?style=flat-square&logo=render)

*4ARKS AI/ML Engineer Intern Take-Home Assignment · Task AI-C*

</div>

---

## ✨ Overview

**LeadIQ** is an end-to-end machine learning application that helps coaching institutes identify high-potential student enquiries, prioritize counselor outreach, and make data-driven enrollment decisions.

The system transforms enquiry information into an actionable enrollment prediction with a **0–100 lead score**, **three explainable feature-level reasons**, and a **recommended next action**.

<table>
<tr>
<td align="center" width="25%">
<h2>2,000</h2>
Synthetic Enquiries
</td>
<td align="center" width="25%">
<h2>15</h2>
Models Evaluated
</td>
<td align="center" width="25%">
<h2>87.50%</h2>
Top-Decile Precision¹
</td>
<td align="center" width="25%">
<h2>0.7668</h2>
ROC-AUC¹
</td>
</tr>
<tr>
<td align="center">
<h2>70.30%</h2>
Confirmation Accuracy¹
</td>
<td align="center">
<h2>38.31 ms</h2>
Predictor Latency
</td>
<td align="center">
<h2>14/14</h2>
Tests Passed
</td>
<td align="center">
<h2>$0.00</h2>
External LLM Cost / 100 Requests
</td>
</tr>
</table>

<sub>¹ Independent synthetic confirmation dataset, seed 7777, n=2,000. These results do not establish real-world generalization.</sub>

<br/>

<div align="center">
<img src="reports/figures/aurora_overview.png" alt="LeadIQ Dashboard" width="100%"/>
</div>

> [!NOTE]
> LeadIQ uses synthetic, non-PII data. The application is a machine learning demonstration prototype and does not process real student records.

---

## 📑 Navigation

<div align="center">

[Live Demo](#-live-application) ·
[Features](#-key-features) ·
[Dashboard](#-dashboard-showcase) ·
[Architecture](#-system-architecture) ·
[Dataset](#-dataset) ·
[Models](#-model-comparison) ·
[Evaluation](#-evaluation-results) ·
[API](#-rest-api) ·
[Installation](#-getting-started)

</div>

---

## 🌐 Live Application

| Service | Access |
|---|---|
| 🖥️ Interactive Dashboard | [Launch LeadIQ](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/) |
| ⚡ FastAPI Backend | [Backend Service](https://leadiq-api.onrender.com) |
| 📘 Swagger Documentation | [Explore API](https://leadiq-api.onrender.com/docs) |
| 💚 Health Check | [Check Service Health](https://leadiq-api.onrender.com/health) |
| 📊 Evaluation Report | [View Report](reports/evaluation_report.md) |
| 🧪 Optimization Experiments | [View Experiments](reports/model_optimization_report.md) |
| 🏆 Final Model Comparison | [View Final Experiments](reports/final_controlled_report.md) |

> [!TIP]
> The backend is hosted on Render's free tier. The first request after inactivity may take longer due to a cold start.

---

## 🎯 Problem Statement

Coaching institutes receive student enquiries from multiple channels, including Instagram, referrals and walk-ins.

Treating every enquiry equally can result in delayed responses, inefficient counselor allocation and missed enrollment opportunities.

LeadIQ addresses this problem through intelligent lead prioritization.

<table>
<tr>
<th>Traditional Approach</th>
<th>LeadIQ Approach</th>
</tr>
<tr>
<td>Manual lead prioritization</td>
<td>ML-powered enrollment scoring</td>
</tr>
<tr>
<td>Subjective counselor decisions</td>
<td>Feature-level explanations</td>
</tr>
<tr>
<td>Identical follow-up strategy</td>
<td>Score-based next actions</td>
</tr>
<tr>
<td>Limited performance visibility</td>
<td>Interactive analytics and evaluation</td>
</tr>
</table>

---

## 🚀 Key Features

<table>
<tr>
<td width="50%">

### 🎯 Intelligent Lead Scoring

Predict enrollment probability and generate a normalized 0–100 lead score.

</td>
<td width="50%">

### 🧠 Explainable Machine Learning

Provide three feature-level reasons using additive log-odds attribution.

</td>
</tr>
<tr>
<td>

### ⚡ Next Best Action

Recommend immediate calls, fee details or scheduled follow-ups.

</td>
<td>

### 📊 Advanced Analytics

Explore conversion trends, lead distributions and model performance.

</td>
</tr>
<tr>
<td>

### 🧪 15-Model Experimentation

Compare classification models, ensembles and optimized pipelines.

</td>
<td>

### 📁 Batch Lead Scoring

Process multiple enquiries through CSV uploads and REST API requests.

</td>
</tr>
<tr>
<td>

### 🎨 Aurora Dashboard

Modern glassmorphism-inspired interface with light and dark themes.

</td>
<td>

### ☁️ Cloud Deployment

FastAPI backend and Streamlit frontend with health checks and rollback support.

</td>
</tr>
</table>

---

## 🖥️ Dashboard Showcase

LeadIQ features five interactive pages with a dedicated model comparison section.

<table>
<tr>
<td width="50%" align="center">
<strong>01 — Overview</strong>
<br/><br/>
<a href="reports/figures/aurora_overview.png">
<img src="reports/figures/aurora_overview.png" width="100%" alt="Overview"/>
</a>
</td>
<td width="50%" align="center">
<strong>02 — Score a Lead</strong>
<br/><br/>
<a href="reports/figures/aurora_score_lead.png">
<img src="reports/figures/aurora_score_lead.png" width="100%" alt="Lead Scoring"/>
</a>
</td>
</tr>
<tr>
<td align="center">
<strong>03 — Lead Management</strong>
<br/><br/>
<a href="reports/figures/aurora_lead_management.png">
<img src="reports/figures/aurora_lead_management.png" width="100%" alt="Lead Management"/>
</a>
</td>
<td align="center">
<strong>04 — Analytics</strong>
<br/><br/>
<a href="reports/figures/aurora_analytics.png">
<img src="reports/figures/aurora_analytics.png" width="100%" alt="Analytics"/>
</a>
</td>
</tr>
<tr>
<td align="center">
<strong>05 — Model Performance</strong>
<br/><br/>
<a href="reports/figures/aurora_model_performance.png">
<img src="reports/figures/aurora_model_performance.png" width="100%" alt="Model Performance"/>
</a>
</td>
<td align="center">
<strong>06 — Model Comparison</strong>
<br/><br/>
<a href="reports/figures/aurora_model_comparison_15.png">
<img src="reports/figures/aurora_model_comparison_15.png" width="100%" alt="Model Comparison"/>
</a>
</td>
</tr>
</table>

<div align="center">

[![Launch Dashboard](https://img.shields.io/badge/Experience%20LeadIQ-Live%20Dashboard-6366F1?style=for-the-badge&logo=streamlit&logoColor=white)](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/)

</div>

---

## 🛠️ Technology Stack

<div align="center">

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)

</div>

| Layer | Technologies |
|---|---|
| Machine Learning | Scikit-learn |
| Experimental Models | XGBoost, LightGBM, CatBoost |
| Feature Engineering | SplineTransformer, OneHotEncoder, StandardScaler |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI, Pydantic, Uvicorn |
| Frontend | Streamlit |
| Visualization | Plotly |
| Serialization | Joblib |
| Testing | Pytest |
| Deployment | Render, Streamlit Community Cloud |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    A["Synthetic Data Generation"] --> B[("2,000 Student Enquiries")]
    B --> C["Exploratory Data Analysis"]
    B --> D["Feature Engineering"]
    D --> E["15-Model Experimentation"]
    E --> F["Model Selection"]
    F --> G[("Spline Logistic Regression")]
    F --> H["Evaluation Reports"]
    G --> I["FastAPI Prediction Engine"]
    H --> I
    I --> J["0–100 Lead Score"]
    I --> K["Top 3 Explanations"]
    I --> L["Next Best Action"]
    J --> M["Aurora Streamlit Dashboard"]
    K --> M
    L --> M

    style A fill:#4338ca,color:#fff
    style E fill:#7c3aed,color:#fff
    style G fill:#059669,color:#fff
    style I fill:#0f766e,color:#fff
    style M fill:#4f46e5,color:#fff
```

### Prediction Workflow

```mermaid
flowchart LR
    A["Student Enquiry"] --> B["Input Validation"]
    B --> C["Feature Transformation"]
    C --> D["ML Inference"]
    D --> E["Probability"]
    E --> F["Lead Score"]
    D --> G["Log-Odds Attribution"]
    F --> H["Action Recommendation"]
```

---

## 📂 Dataset

The original dataset contains **2,000 synthetic student enquiries**, generated using a reproducible probabilistic log-odds model.

### Dataset Summary

| Attribute | Value |
|---|---:|
| Total Records | 2,000 |
| Joined | 1,085 |
| Not Joined | 915 |
| Positive Class Rate | 54.25% |
| Missing Values | 0 |
| Duplicate Records | 0 |
| Random Seed | 42 |

### Dataset Schema

| Column | Description |
|---|---|
| `enquiry_id` | Unique enquiry identifier |
| `course` | Requested course |
| `source` | Acquisition channel |
| `response_time_hours` | Time taken to respond |
| `number_of_followups` | Completed follow-ups |
| `location` | Student location |
| `outcome` | Joined or not joined |

### Synthetic Data Generation

The generator simulates relationships between enrollment probability and enquiry characteristics.

Gaussian noise is introduced into the underlying log-odds function before sampling outcomes.

This creates realistic uncertainty rather than artificially deterministic labels.

No real student information is used.

[View Dataset](data/student_enquiries.csv) · [Generation Script](scripts/generate_dataset.py)

---

## ⚙️ Feature Engineering

The production pipeline incorporates:

- Log-transformed response time.
- Response-time regime indicators.
- Follow-up regime indicators.
- Source and course interactions.
- One-hot encoding.
- Numerical feature standardization.
- Nonlinear spline transformations.

All preprocessing is integrated into the serialized model pipeline.

Only information available at the defined scoring time is intended to be used.

---

## 🧪 Model Development

The project evolved from a Random Forest baseline into an optimized, explainable Spline Logistic Regression pipeline.

```mermaid
flowchart LR
    A["Random Forest Baseline"] --> B["8 Initial Algorithms"]
    B --> C["Feature Engineering"]
    C --> D["Hyperparameter Tuning"]
    D --> E["Ensemble Experiments"]
    E --> F["Spline Logistic Regression"]

    style F fill:#059669,color:#fff
```

The experimentation process included stratified cross-validation, hyperparameter tuning, calibration analysis, ensemble learning, ranking metrics and independent synthetic confirmation.

---

## 🏆 Model Comparison

### All 15 Evaluated Model Variants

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
| ⭐ **Spline Logistic Regression** | **71.44%** | **0.7727** | **70.30%** | **0.7668** |
| LR + CatBoost | 71.13% | 0.7716 | 70.20% | 0.7650 |
| LR + Gradient Boosting | 71.44% | 0.7725 | 70.30% | 0.7642 |
| LR + CatBoost + XGBoost | 71.19% | 0.7719 | 70.40% | 0.7648 |
| Stacking Ensemble | **71.75%** | 0.7707 | 70.25% | 0.7633 |

> Cross-validation uses 1,600 training records. Independent confirmation uses 2,000 newly generated synthetic records with seed 7777. N/A indicates an unavailable measurement. Baseline and optimized results originate from different documented experiment stages.

### Best Results by Metric

| Metric | Best Model | Result |
|---|---|---:|
| Cross-Validation Accuracy | Stacking Ensemble | 71.75% |
| Cross-Validation ROC-AUC | Spline Logistic Regression | 0.7727 |
| Confirmation Accuracy | Optimized Logistic Regression | 70.80% |
| Confirmation ROC-AUC | Spline Logistic Regression | 0.7668 |

---

## ⭐ Selected Production Model

<div align="center">

![Selected](https://img.shields.io/badge/Selected%20Model-Spline%20Logistic%20Regression-059669?style=for-the-badge)

</div>

The production model combines nonlinear spline transformations with Logistic Regression.

```python
SplineTransformer(n_knots=5, degree=3)
OneHotEncoder(handle_unknown="ignore")
StandardScaler()
LogisticRegression(C=0.05)
```

### Why Spline Logistic Regression?

- Highest reported cross-validation ROC-AUC.
- Strong independent confirmation ranking performance.
- Improved probability calibration.
- Exact additive log-odds attribution.
- Low computational overhead.
- No additional boosting libraries required during production inference.

Although optimized Logistic Regression achieved slightly higher confirmation accuracy, the spline model was selected using cross-validation before evaluating the final confirmation dataset.

The selection prioritizes ranking, calibration, explainability and deployment efficiency rather than accuracy alone.

---

## 📊 Evaluation Results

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
| Lift@10% | 1.751× | 1.670× |

### Baseline vs. Optimized Model

Both models evaluated on the same seed-7777 confirmation dataset.

| Metric | Random Forest | Spline Logistic Regression |
|---|---:|---:|
| Accuracy | 69.10% | **70.30%** |
| Precision | 70.21% | **71.10%** |
| Recall | 71.47% | **73.00%** |
| F1-Score | 70.83% | **72.03%** |
| ROC-AUC | 0.7534 | **0.7668** |
| Brier Score ↓ | 0.2027 | **0.1964** |
| Precision@10% | 85.50% | **87.50%** |
| Precision@20% | 81.75% | **84.75%** |

### Business Interpretation

On the independent synthetic confirmation dataset, 87.50% of the highest-scoring 10% of enquiries converted.

This demonstrates the potential usefulness of prioritizing counselor outreach by predicted enrollment probability.

### Curated Scenario Evaluation

![Scenarios](https://img.shields.io/badge/Scenario%20Checks-30%2F30%20Passed-16A34A?style=for-the-badge)

> [!IMPORTANT]
> The 100% curated scenario result is a functional sanity check, not a generalization accuracy estimate. The original holdout was examined during earlier development. Independent synthetic confirmation does not establish performance on real student data.

[Read Complete Evaluation Report](reports/evaluation_report.md)

---

## 🎯 Lead Scoring Logic

```text
Lead Score = Round(Enrollment Probability × 100)
```

<table>
<tr>
<th>Score Range</th>
<th>Category</th>
<th>Recommended Action</th>
</tr>
<tr>
<td>80–100</td>
<td>🔴 <strong>HOT</strong></td>
<td>📞 Call today</td>
</tr>
<tr>
<td>50–79</td>
<td>🟠 <strong>WARM</strong></td>
<td>📧 Send fee details</td>
</tr>
<tr>
<td>0–49</td>
<td>🔵 <strong>COLD</strong></td>
<td>📅 Follow up in 3 days</td>
</tr>
</table>

These thresholds are prototype business rules and should be validated using real enrollment outcomes and counselor capacity.

---

## 🧠 Explainable AI

LeadIQ uses mathematically exact additive log-odds attribution relative to a transformed reference baseline.

```text
Contribution = (Transformed Feature - Reference Feature) × Coefficient
```

The explanation engine aggregates:

- Spline basis contributions.
- One-hot encoded categorical contributions.
- Binary regime indicators.
- Engineered interaction contributions.

Interaction contributions are allocated equally between the associated original features.

The system returns the three most influential original features as understandable reasons.

> Feature attribution explains model behavior. It does not establish causality.

---

## 🔌 REST API

### Available Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API information |
| `GET` | `/health` | Service and model health |
| `POST` | `/predict` | Single enquiry scoring |
| `POST` | `/predict/batch` | Batch enquiry scoring |
| `GET` | `/enquiries` | Retrieve scored enquiries |
| `GET` | `/model/metrics` | Model evaluation metrics |
| `GET` | `/docs` | Swagger documentation |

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

<div align="center">

[![Swagger](https://img.shields.io/badge/Try%20the%20API-Swagger%20UI-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://leadiq-api.onrender.com/docs)

</div>

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11
- Git
- pip

### 1. Clone Repository

```bash
git clone https://github.com/desumanikanta/LeadIQ.git
cd LeadIQ
```

### 2. Configure Environment

<details open>
<summary><strong>Windows — PowerShell</strong></summary>

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

</details>

<details>
<summary><strong>Linux / macOS</strong></summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

</details>

### 3. Generate Data and Train Model

```bash
python -m scripts.generate_dataset
python -m scripts.run_eda
python -m scripts.train_model
python -m scripts.evaluate_model
```

### 4. Start Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 5. Start Frontend

Open a separate terminal and activate the virtual environment.

```bash
streamlit run dashboard/streamlit_app.py --server.port 8501
```

### Local Services

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| Backend | http://localhost:8000 |
| Swagger | http://localhost:8000/docs |

---

## 📁 Project Structure

<details>
<summary><strong>Click to explore repository structure</strong></summary>

```text
LeadIQ/
│
├── app/
│   ├── main.py
│   └── services/
│       ├── features.py
│       ├── predictor.py
│       └── explainer.py
│
├── dashboard/
│   ├── streamlit_app.py
│   ├── components.py
│   └── styles.py
│
├── data/
│   ├── student_enquiries.csv
│   └── evaluation_cases.csv
│
├── models/
│   └── lead_scoring_model.joblib
│
├── scripts/
│   ├── generate_dataset.py
│   ├── run_eda.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   ├── optimize_experiments.py
│   └── final_controlled_experiments.py
│
├── reports/
│   ├── figures/
│   ├── metrics.json
│   ├── evaluation_report.md
│   ├── optimization_results.json
│   ├── model_optimization_report.md
│   ├── final_controlled_results.json
│   └── final_controlled_report.md
│
├── docs/
│   └── architecture.md
│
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

</details>

---

## 🧪 Automated Testing

<div align="center">

![Tests](https://img.shields.io/badge/Automated%20Tests-14%2F14%20Passed-16A34A?style=for-the-badge&logo=pytest&logoColor=white)

</div>

Run the test suite:

```bash
pytest -v
```

Testing covers:

- Prediction correctness.
- Input validation.
- Preprocessing.
- API functionality.
- Additive log-odds attribution correctness.

All five dashboard pages were also verified locally through browser-based testing.

---

## ⚡ Performance and Cost

<table>
<tr>
<td align="center" width="33%">
<h2>9.98 ms</h2>
Model-Only Latency
</td>
<td align="center" width="33%">
<h2>38.31 ms</h2>
Complete Predictor Latency
</td>
<td align="center" width="33%">
<h2>26.1</h2>
Sequential Predictions/sec
</td>
</tr>
<tr>
<td align="center">
<h2>150.38 MB</h2>
Process RSS
</td>
<td align="center">
<h2>154.44 MB</h2>
Peak Memory
</td>
<td align="center">
<h2>$0.00</h2>
External LLM Cost / 100 Requests
</td>
</tr>
</table>

Performance measurements were obtained using a warmed local benchmark.

Complete predictor latency includes feature engineering, inference, explanations and response construction.

Cloud network latency and cold-start delays are excluded.

### Infrastructure Cost Estimate

| Component | Prototype Cost |
|---|---|
| External LLM API | $0.00 |
| Render Backend | Free Tier |
| Streamlit Frontend | Free Tier |
| Model Inference | Local Scikit-learn |

For an illustrative $7/month hosting plan processing 100,000 requests per month:

```text
Cost per 100 requests = ($7 / 100,000) × 100
                      = $0.007
```

Actual infrastructure costs depend on traffic, hosting plans and availability requirements.

---

## ☁️ Deployment

```mermaid
flowchart LR
    A["GitHub Repository"] --> B["Render"]
    A --> C["Streamlit Community Cloud"]
    C -->|"REST API Requests"| B
    B --> D["Serialized ML Pipeline"]

    style A fill:#181717,color:#fff
    style B fill:#059669,color:#fff
    style C fill:#dc2626,color:#fff
```

| Component | Configuration |
|---|---|
| Backend Hosting | Render |
| Frontend Hosting | Streamlit Community Cloud |
| Python Runtime | 3.11.9 |
| Backend Health Check | `/health` |
| Backend Configuration | `render.yaml` |
| Frontend Entry Point | `dashboard/streamlit_app.py` |

### Streamlit Configuration

```toml
BACKEND_URL = "https://leadiq-api.onrender.com"
```

### Release Rollback

The previous Random Forest release is preserved using the Git tag:

```text
v1.0-rf-baseline
```

Rollback restores the complete previous release, including the model, predictor, explainer and associated application code.

---

## 🔒 Security and Privacy

- Synthetic data only.
- No real student personal information.
- Pydantic input validation.
- Batch request limits.
- Structured application logging.
- Environment-based configuration.
- Secrets excluded from version control.
- No external LLM dependency.

Production use would require authentication, authorization, rate limiting, privacy controls and monitoring.

---

## 📋 Business Assumptions

- Historical enquiry behavior can provide useful enrollment signals.
- Response time and follow-up count are measured at scoring time.
- Lead scores support counselor decisions rather than replacing them.
- Hot, Warm and Cold thresholds are configurable business rules.
- Recommended actions are suggestions, not automatically executed communications.
- Predicted probabilities reflect the synthetic training distribution.

---

## ⚠️ Limitations

<details open>
<summary><strong>Model and deployment limitations</strong></summary>

- Training and evaluation use synthetic data.
- Randomness in synthetic outcomes limits achievable accuracy.
- Important real-world factors such as affordability and student intent are unavailable.
- The original holdout was examined during development.
- Curated scenario results are not unbiased accuracy estimates.
- Independent synthetic confirmation does not establish real-world performance.
- Feature attribution describes model behavior rather than causality.
- Free-tier cloud hosting may introduce cold starts.

</details>

---

## 🔮 Future Roadmap

- [ ] Integrate consented real-world enrollment data.
- [ ] Add time-based validation and temporal leakage checks.
- [ ] Introduce additional student engagement features.
- [ ] Recalibrate enrollment probabilities.
- [ ] Optimize lead thresholds based on counselor capacity.
- [ ] Integrate CRM platforms.
- [ ] Add authentication and role-based access.
- [ ] Introduce drift detection and model monitoring.
- [ ] Implement automated retraining workflows.

---

## ✅ Project Completion

| Deliverable | Status |
|---|---|
| Synthetic Dataset | ✅ Completed |
| Exploratory Data Analysis | ✅ Completed |
| ML Model Training | ✅ Completed |
| 15-Model Experimentation | ✅ Completed |
| Explainable Lead Scoring | ✅ Completed |
| Next Action Recommendation | ✅ Completed |
| REST API | ✅ Completed |
| Interactive Dashboard | ✅ Completed |
| Evaluation Report | ✅ Completed |
| Automated Testing | ✅ 14/14 Passed |
| Cloud Deployment | ✅ Completed |

---

## 📚 Documentation

| Document | Description |
|---|---|
| [Evaluation Report](reports/evaluation_report.md) | Final model evaluation and limitations |
| [Optimization Report](reports/model_optimization_report.md) | Initial optimization experiments |
| [Final Controlled Experiments](reports/final_controlled_report.md) | Final model selection |
| [Architecture](docs/architecture.md) | System design |
| [Evaluation Metrics](reports/metrics.json) | Machine-readable performance metrics |
| [Optimization Results](reports/optimization_results.json) | Experimental results |
| [Final Experiment Results](reports/final_controlled_results.json) | Final comparison data |

---

## 👨‍💻 Author

<div align="center">

### Manikanta Naveen Kumar Desu

**AI/ML & Generative AI Developer**

B.Tech — Electronics and Communication Engineering

Former ML Data Associate at Amazon

Passionate about Machine Learning, Generative AI, Agentic AI and building intelligent applications.

[![GitHub](https://img.shields.io/badge/GitHub-desumanikanta-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/desumanikanta)

</div>

---

<div align="center">

### ◈ LeadIQ

**Turning student enquiries into actionable enrollment intelligence.**

Built with Python, Machine Learning and Explainable AI.

[![Live Demo](https://img.shields.io/badge/Explore%20LeadIQ-6366F1?style=for-the-badge&logo=streamlit&logoColor=white)](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/)

<sub>Designed and developed for the 4ARKS AI/ML Engineer Intern Take-Home Assignment.</sub>

</div>
