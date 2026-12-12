# LeadIQ – Intelligent Student Enquiry Scoring System

**4ARKS AI/ML Engineer Intern Take-Home Assignment · Task ID: AI-C**

LeadIQ helps coaching institutes prioritize student enquiries by predicting enrollment probability, converting it into a **0–100 Lead Score**, explaining the **top 3 feature-level reasons** using **mathematically exact additive log-odds attribution**, and recommending the **next best action** (`Call today`, `Send fee details`, or `Follow up in 3 days`).

> **Note:** All datasets, metrics, and dashboard views are based on **synthetic, non-PII data** (`n=2,000`). Core inference runs 100% locally with **$0.00 external LLM API cost**.

## Live Application

| Service | Link |
| :--- | :--- |
| **Interactive Dashboard (Streamlit Cloud)** | [Launch LeadIQ](https://leadiq-gxsfo5uelcyffshcnh9rrq.streamlit.app/) |
| **FastAPI Backend (Render)** | [https://leadiq-api.onrender.com](https://leadiq-api.onrender.com) |
| **Swagger API Docs** | [https://leadiq-api.onrender.com/docs](https://leadiq-api.onrender.com/docs) |
| **API Health Check** | [https://leadiq-api.onrender.com/health](https://leadiq-api.onrender.com/health) |

> *The backend is hosted on Render's free tier; initial requests after inactivity may experience cold-start delays.*

---

## Key Features

- **Reproducible Synthetic Dataset**: 2,000 realistic student enquiries (`data/student_enquiries.csv`) generated via a probabilistic log-odds model with Gaussian noise (`seed=42`).
- **Automated EDA**: 6 exploratory charts saved in `reports/figures/` covering class balance, source, course, location, response time, and follow-ups.
- **Validated `SplineLogisticRegression` Pipeline**: Stratified 80/20 split, domain feature engineering (`log_response_time`, response-time & follow-up regimes, `source × course` interaction), `SplineTransformer(n_knots=5, degree=3)`, `OneHotEncoder(handle_unknown="ignore")`, `StandardScaler`, and `LogisticRegression(C=0.05)`.
- **Additive Log-Odds Explainability**: Aggregates one-hot, spline basis, binary indicator, and `source × course` interaction contributions back to the 5 original features for exact top-3 explanations.
- **FastAPI Backend**: REST API (`/health`, `/predict`, `/predict/batch`, `/enquiries`, `/model/metrics`) with Pydantic validation, startup model loading, structured logging, batch-size limits, and Swagger UI (`/docs`).
- **Aurora AI Streamlit Frontend**: Floating frosted-glass sidebar, Midnight Aurora & Pastel Light themes, custom SVG logo & `IQ-Bot` mascot, full-circle radial score ring, interactive Plotly storytelling, CRM Lead Management with `@st.dialog`, and a 15-model comparison dashboard.

---

## Architecture

```mermaid
flowchart LR
    A[scripts/generate_dataset.py] --> B[(data/student_enquiries.csv)]
    B --> C[scripts/run_eda.py]
    B --> D[scripts/train_model.py]
    D --> E[(models/lead_scoring_model.joblib\nSplineLogisticRegression)]
    E --> F[scripts/evaluate_model.py]
    G[(data/evaluation_cases.csv)] --> F
    F --> H[(reports/metrics.json)]
    E --> I[FastAPI Backend\napp/main.py]
    H --> I
    I -->|REST JSON| J[Aurora AI Streamlit App\ndashboard/streamlit_app.py]
```

---

## Summarized Model Comparison (Synthetic Data)

Across 15 evaluated models (5-fold Stratified CV on `n=1,600` training data, plus independent confirmation on `n=2,000`, `seed=7777`):

| Model | 5-Fold CV Acc | 5-Fold CV ROC-AUC | Seed-7777 Acc | Seed-7777 ROC-AUC | Seed-7777 P@10% | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (baseline) | 0.6713 | 0.7286 | N/A | N/A | N/A | N/A |
| Random Forest (baseline) | 0.6963 | 0.7581 | 0.6910 | 0.7534 | 0.8550 | 67.47 |
| Tuned CatBoost (OHE) | 0.7081 | 0.7661 | 0.6975 | 0.7560 | 0.8350 | 9.41 |
| Optimized Logistic Regression | 0.7125 | 0.7708 | **0.7080** | 0.7653 | 0.8800 | **5.89** |
| Stacking Ensemble (`LR+CB+XGB`) | **0.7175** | 0.7707 | 0.7025 | 0.7633 | 0.8800 | 28.89 |
| **Spline Logistic Regression (Production)** | 0.7144 | **0.7727** | 0.7030 | **0.7668** | **0.8750** | 6.80 |

- **Holdout Split (`n=400`)**: Accuracy `0.6825` | Precision `0.7273` | Recall `0.6636` | F1 `0.6940` | ROC-AUC `0.7583` | PR-AUC `0.7945` | Brier `0.1988` | **Precision@10% `0.9500`**.
- **30-Case Scenario Sanity Check (`data/evaluation_cases.csv`)**: `100.0%` (`30 / 30`).
- *(Full 15-model comparison tables are in [reports/evaluation_report.md](reports/evaluation_report.md).)*

---

## Dashboard Screenshots

![LeadIQ Overview](reports/figures/aurora_overview.png)
![LeadIQ Score a Lead](reports/figures/aurora_score_lead.png)
![LeadIQ Lead Management](reports/figures/aurora_lead_management.png)
![LeadIQ Analytics](reports/figures/aurora_analytics.png)
![LeadIQ Model Performance](reports/figures/aurora_model_performance.png)
![LeadIQ 15-Model Comparison](reports/figures/aurora_model_comparison_15.png)

---

## Installation & Running Locally

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env

python -m scripts.generate_dataset
python -m scripts.run_eda
python -m scripts.train_model
python -m scripts.evaluate_model

# Terminal 1: FastAPI Backend
uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit Frontend
streamlit run dashboard/streamlit_app.py --server.port 8501
```

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env

python -m scripts.generate_dataset
python -m scripts.run_eda
python -m scripts.train_model
python -m scripts.evaluate_model

uvicorn app.main:app --host 127.0.0.1 --port 8000 &
streamlit run dashboard/streamlit_app.py --server.port 8501
```

---

## Testing & Deployment

- **Automated Tests (`14 / 14` passing)**: `pytest -v`
- **Cost, Latency & Memory**: `$0.00 / 100 requests` external LLM API cost (infrastructure/hosting priced separately from inference—e.g. Render 512 MB free tier / Streamlit Cloud free tier for prototypes, or ~\$7–\$25/mo for always-on compute); `9.98 ms` model-only `predict_proba` latency vs. `38.31 ms` complete end-to-end `predict_one` latency (`26.1 req/sec`, incl. feature engineering & additive log-odds explanations); `150.38 MB` full-process RSS (`154.44 MB` peak).
- **Deployment & Rollback**: Configured for **Render** (`render.yaml`, `Python 3.11.9`, `/health` check) and **Streamlit Community Cloud** (`dashboard/streamlit_app.py` with `BACKEND_URL` secret). Full-release rollback to the previous Random Forest baseline (model, predictor, explainer, and scripts) is tagged at `v1.0-rf-baseline`.
