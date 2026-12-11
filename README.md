<div align="center">

# LeadIQ — Intelligent Lead Scoring System

### Predict Smarter. Prioritize Better. Convert Faster.

An end-to-end explainable machine learning application that helps coaching institutes prioritize student enquiries and make data-driven enrollment decisions.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-Explainable_AI-8B5CF6?style=for-the-badge)
![Tests](https://img.shields.io/badge/Tests-13%2F13_Passed-success?style=for-the-badge)

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_LeadIQ-6366F1?style=for-the-badge)](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/)
[![API](https://img.shields.io/badge/REST_API-Live-009688?style=for-the-badge)](https://leadiq-api.onrender.com)
[![Swagger](https://img.shields.io/badge/API_Docs-Swagger-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://leadiq-api.onrender.com/docs)

</div>

---

## Overview

Coaching institutes receive hundreds of student enquiries through
different acquisition channels. Manually identifying high-potential
students can be inefficient and time-consuming.

**LeadIQ** solves this problem by combining predictive machine learning,
explainable AI and an interactive lead management dashboard.

The application predicts enrollment probability, generates a lead
score between 0 and 100, explains the top three contributing factors,
and recommends the next best action.

## Live Application

| Service | Link |
|---|---|
| Interactive Dashboard | [Launch LeadIQ](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/) |
| FastAPI Backend | [Backend API](https://leadiq-api.onrender.com) |
| API Documentation | [Swagger UI](https://leadiq-api.onrender.com/docs) |
| API Health | [Health Check](https://leadiq-api.onrender.com/health) |
| Source Code | [GitHub Repository](https://github.com/desumanikanta/LeadIQ) |

> The backend is hosted on Render's free tier. Initial requests
> after inactivity may experience cold-start delays.

---

## Key Features

- **Intelligent Lead Scoring** — Predict enrollment probability
  and generate a score from 0 to 100.
- **Explainable AI** — SHAP-based explanations identifying the
  top three influential prediction factors.
- **Actionable Recommendations** — Recommend appropriate
  follow-up actions based on lead priority.
- **Batch Predictions** — Score multiple enquiries using CSV uploads.
- **Lead Management** — Explore and prioritize student enquiries.
- **Interactive Analytics** — Visualize enrollment trends and
  acquisition channel performance.
- **Model Performance Dashboard** — Explore evaluation metrics
  and model comparisons.
- **Modern Interface** — Glassmorphism-inspired dashboard with
  light and dark themes.
- **REST API** — FastAPI backend with interactive Swagger documentation.
- **Zero External LLM Dependency** — All inference runs using
  locally loaded machine learning models.

---

## Application Screenshots

### Overview Dashboard

![Overview Dashboard](reports/figures/aurora_overview.png)

### Intelligent Lead Scoring

![Lead Scoring](reports/figures/aurora_score_lead.png)

### Lead Management

![Lead Management](reports/figures/aurora_lead_management.png)

### Analytics

![Analytics](reports/figures/aurora_analytics.png)

### Model Performance

![Model Performance](reports/figures/aurora_model_performance.png)

---

## System Architecture

```mermaid
flowchart TD
    A[Synthetic Data Generation] --> B[Student Enquiry Dataset]
    B --> C[Exploratory Data Analysis]
    B --> D[Preprocessing Pipeline]
    D --> E[Model Training and Cross Validation]
    E --> F[Random Forest Model]
    E --> G[Model Evaluation]
    F --> H[FastAPI Backend]
    G --> H
    H --> I[SHAP Explainability]
    H --> J[Lead Scoring Engine]
    J --> K[Action Recommendation]
    I --> L[Streamlit Dashboard]
    K --> L
    L --> M[End User]
```

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python 3.11 |
| Machine Learning | Scikit-learn, Random Forest, Logistic Regression |
| Explainable AI | SHAP |
| Data Processing | Pandas, NumPy |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | Streamlit, Custom CSS, SVG |
| Visualization | Plotly, Matplotlib, Seaborn |
| Model Serialization | Joblib |
| Testing | Pytest, HTTPX |
| Containerization | Docker, Docker Compose |
| Cloud Hosting | Render, Streamlit Community Cloud |
| Version Control | Git, GitHub |

---

## Dataset

LeadIQ uses a reproducible synthetic dataset containing
**2,000 student enquiries**.

The dataset is generated using a probabilistic log-odds model
with Gaussian noise and a fixed random seed.

### Input Features

| Feature | Description |
|---|---|
| Course | Course requested by the student |
| Source | Enquiry acquisition channel |
| Response Time | Time taken to respond in hours |
| Number of Follow-ups | Previous follow-up interactions |
| Location | Student location |
| Outcome | Whether the student enrolled |

### Dataset Statistics

| Metric | Value |
|---|---:|
| Total Records | 2,000 |
| Enrolled Students | 1,085 |
| Not Enrolled | 915 |
| Enrollment Rate | 54.25% |
| Training Samples | 1,600 |
| Testing Samples | 400 |
| Random Seed | 42 |

All records are synthetic and contain no real student personally
identifiable information.

---

## Machine Learning Methodology

The machine learning pipeline includes:

1. Synthetic dataset generation.
2. Exploratory data analysis.
3. Stratified 80/20 train-test split.
4. One-hot encoding of categorical features.
5. Standard scaling of numerical features.
6. Five-fold stratified cross-validation.
7. Model comparison and selection.
8. Independent holdout evaluation.
9. SHAP-based prediction explanations.
10. Model serialization using Joblib.

Two classification algorithms were evaluated:

- Logistic Regression
- Random Forest Classifier

Random Forest was selected based on its stronger cross-validation
ROC-AUC and overall cross-validation performance.

---

## Model Performance

### Five-Fold Cross-Validation

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 67.13% | 68.85% | 72.12% | 70.36% | 0.7309 |
| **Random Forest** | **69.62%** | **71.74%** | **72.93%** | **72.29%** | **0.7607** |

### Independent Holdout Evaluation

| Metric | Random Forest | Logistic Regression |
|---|---:|---:|
| Accuracy | 66.50% | 66.25% |
| Precision | 72.19% | 70.50% |
| Recall | 62.21% | 64.98% |
| F1 Score | 66.83% | 67.63% |
| ROC-AUC | 0.7442 | 0.7328 |
| Brier Score | 0.2070 | 0.2087 |

### Scenario-Based Evaluation

| Metric | Result |
|---|---:|
| Evaluation Cases | 30 |
| Correct Classifications | 30 |
| Scenario Accuracy | 100% |

> The 30 curated scenarios are functional sanity checks and
> are subject to selection bias. The independent 400-record
> holdout evaluation provides the primary estimate of model
> generalization on the synthetic data distribution.

---

## Explainable AI

LeadIQ uses SHAP to make individual machine learning predictions
interpretable.

The explanation engine:

- Calculates feature-level prediction contributions.
- Groups encoded features into their original feature categories.
- Identifies the three most influential features.
- Displays positive and negative prediction contributions.
- Provides understandable explanations alongside each lead score.

Logistic Regression is additionally supported through exact
coefficient-based log-odds attribution.

Feature contributions describe model behavior and should not be
interpreted as proof of causal relationships.

---

## Lead Prioritization

The predicted enrollment probability is converted into a
lead score between 0 and 100.

| Score | Priority | Recommended Action |
|---|---|---|
| 80–100 | Hot | Call today |
| 50–79 | Warm | Send fee details |
| 0–49 | Cold | Follow up in 3 days |

The thresholds are configurable through environment variables.

---

## REST API

The backend provides a validated REST API built using FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Application and model health |
| POST | `/predict` | Single enquiry prediction |
| POST | `/predict/batch` | Batch enquiry prediction |
| GET | `/enquiries` | Retrieve scored enquiries |
| GET | `/model/metrics` | Model evaluation metrics |
| GET | `/docs` | Interactive API documentation |

### Example Prediction Request

```json
{
  "enquiry_id": "LEAD-001",
  "course": "Python",
  "source": "Referral",
  "response_time_hours": 0.5,
  "number_of_followups": 4,
  "location": "Hyderabad"
}
```

### API Response Structure

The prediction endpoint returns:

- Enquiry ID
- Lead score
- Conversion probability
- Lead category
- Three prediction reasons
- Recommended next action
- Validation warnings, when applicable

Test the live API using
[Swagger Documentation](https://leadiq-api.onrender.com/docs).

---

## Project Structure

```text
LeadIQ/
│
├── app/                       # FastAPI backend
│   ├── main.py
│   └── config.py
│
├── dashboard/                 # Streamlit frontend
│   ├── streamlit_app.py
│   ├── components.py
│   └── styles.py
│
├── data/                      # Synthetic datasets
│   ├── student_enquiries.csv
│   └── evaluation_cases.csv
│
├── models/                    # Trained ML artifacts
│   └── lead_scoring_model.joblib
│
├── scripts/                   # ML pipeline
│   ├── generate_dataset.py
│   ├── run_eda.py
│   ├── train_model.py
│   └── evaluate_model.py
│
├── reports/                   # Evaluation and visualizations
│   ├── figures/
│   ├── metrics.json
│   └── evaluation_report.md
│
├── notebooks/
├── docs/
├── tests/
├── .streamlit/
├── .env.example
├── .gitignore
├── .python-version
├── requirements.txt
├── render.yaml
├── Dockerfile
├── docker-compose.yml
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.11
- Git
- pip

### 1. Clone the Repository

```bash
git clone https://github.com/desumanikanta/LeadIQ.git
cd LeadIQ
```

### 2. Create a Virtual Environment

Windows:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Windows:

```powershell
copy .env.example .env
```

Linux / macOS:

```bash
cp .env.example .env
```

### 5. Reproduce the Machine Learning Pipeline

```bash
python -m scripts.generate_dataset
python -m scripts.run_eda
python -m scripts.train_model
python -m scripts.evaluate_model
```

### 6. Start the FastAPI Backend

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### 7. Start the Streamlit Frontend

Open a separate terminal with the virtual environment activated.

```bash
streamlit run dashboard/streamlit_app.py --server.port 8501
```

### Local Application URLs

| Service | URL |
|---|---|
| Dashboard | http://localhost:8501 |
| Backend | http://localhost:8000 |
| Swagger Documentation | http://localhost:8000/docs |

---

## Docker Deployment

Run the application using Docker Compose:

```bash
docker compose up --build
```

---

## Cloud Deployment

```mermaid
flowchart LR
    A[GitHub Repository] --> B[Streamlit Community Cloud]
    A --> C[Render Cloud]
    D[User] --> B
    B -->|REST API| C
    C --> E[Random Forest]
    C --> F[SHAP Explainer]
    E --> C
    F --> C
```

### Frontend

- Platform: Streamlit Community Cloud
- Entry point: `dashboard/streamlit_app.py`
- Configuration: Streamlit Secrets

```toml
BACKEND_URL = "https://leadiq-api.onrender.com"
```

### Backend

- Platform: Render
- Deployment configuration: `render.yaml`
- Framework: FastAPI
- Runtime: Python 3.11

---

## Testing

Run the automated test suite:

```bash
pytest -v
```

### Latest Reported Results

| Test Area | Status |
|---|---|
| Model Inference | Passed |
| API Functionality | Passed |
| Input Validation | Passed |
| Total | 13/13 Passed |

---

## Cost and Performance

| Metric | Result |
|---|---:|
| External LLM API Cost per 100 Requests | $0.00 |
| Average Local Inference Latency | 76.695 ms |
| Sequential Throughput | Approximately 13 requests/sec |
| Estimated Compute Cost per 100 Requests | $0.000021 |

LeadIQ does not require external LLM APIs or paid AI services.

The compute estimate assumes a $7/month CPU container and
represents allocated inference compute time rather than the
total cost of hosting the application.

Actual cloud latency may vary depending on infrastructure,
network conditions and cold starts.

---

## Limitations

- The model is trained exclusively on synthetic data.
- Real-world enrollment behavior may differ from generated patterns.
- Predicted probabilities have not been validated on real enquiries.
- Seasonal enrollment trends are not modeled.
- Counselor effectiveness is not included as an input feature.
- Lead prioritization thresholds require real-world validation.
- Persistent CRM database integration is not implemented.

---

## Future Improvements

- Real-world CRM data integration.
- PostgreSQL-based lead persistence.
- Probability calibration using actual enrollment outcomes.
- Automated model retraining.
- Data drift detection and monitoring.
- Business-specific lead scoring thresholds.
- Role-based authentication.
- Counselor performance analytics.
- Automated follow-up workflows.
- A/B testing of outreach strategies.

---

## Documentation

- [Model Evaluation Report](reports/evaluation_report.md)
- [System Architecture](docs/architecture.md)
- [Live API Documentation](https://leadiq-api.onrender.com/docs)

---

## Author

<div align="center">

### Manikanta Naveen Kumar Desu

**AI/ML & Generative AI Developer**

Passionate about building practical machine learning systems,
explainable AI applications and intelligent automation solutions.

[![GitHub](https://img.shields.io/badge/GitHub-desumanikanta-181717?style=for-the-badge&logo=github)](https://github.com/desumanikanta)

---

**LeadIQ — Turning Student Enquiries into Actionable Intelligence.**

If you find this project useful, consider giving it a star.

</div>
