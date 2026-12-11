# LeadIQ – Intelligent Student Enquiry Scoring System

**4ARKS AI/ML Engineer Intern Take-Home Assignment · Task ID: AI-C**

LeadIQ helps coaching institutes prioritize student enquiries by predicting enrollment probability, converting it into a **0–100 Lead Score**, explaining the **top 3 feature-level reasons** using **SHAP / exact log-odds attribution**, and recommending the **next best action** (`Call today`, `Send fee details`, or `Follow up in 3 days`).

> **Note:** All datasets, metrics, and dashboard views are based on **synthetic, non-PII data** (`n=2,000`). Core inference runs 100% locally with **$0.00 external LLM API cost**.

---

## Key Features

- **Reproducible Synthetic Dataset**: 2,000 realistic student enquiries (`data/student_enquiries.csv`) generated via a probabilistic log-odds model with Gaussian noise (`seed=42`).
- **Automated EDA**: 6 exploratory charts saved in `reports/figures/` covering class balance, source, course, location, response time, and follow-ups.
- **Leakage-Free Scikit-learn Pipeline**: Stratified 80/20 split, `ColumnTransformer` (`OneHotEncoder(handle_unknown="ignore")` + `StandardScaler`), 5-fold Stratified CV on training data comparing **Logistic Regression** vs. **Random Forest**.
- **SHAP & Log-Odds Explainability**: Computes SHAP `TreeExplainer` values (Random Forest) or exact coefficient log-odds contributions (Logistic Regression), grouped back to original feature names.
- **FastAPI Backend**: REST API (`/health`, `/predict`, `/predict/batch`, `/enquiries`, `/model/metrics`) with Pydantic validation, startup model loading, structured logging, batch-size limits, and Swagger UI (`/docs`).
- **Aurora AI Streamlit Frontend**: Floating frosted-glass sidebar, Midnight Aurora & Pastel Light themes, custom SVG logo & `IQ-Bot` mascot, full-circle radial score ring, interactive Plotly storytelling, and CRM-style Lead Management with `@st.dialog` inspection.

---

## Architecture

```mermaid
flowchart LR
    A[scripts/generate_dataset.py] --> B[(data/student_enquiries.csv)]
    B --> C[scripts/run_eda.py]
    B --> D[scripts/train_model.py]
    D --> E[(models/lead_scoring_model.joblib)]
    E --> F[scripts/evaluate_model.py]
    G[(data/evaluation_cases.csv)] --> F
    F --> H[(reports/metrics.json)]
    E --> I[FastAPI Backend\napp/main.py]
    H --> I
    I -->|REST JSON| J[Aurora AI Streamlit App\ndashboard/streamlit_app.py]
```

---

## Technology Stack

- **Language**: Python 3.11
- **ML & Explainability**: Scikit-learn, Pandas, NumPy, SHAP, Joblib, Matplotlib, Seaborn
- **Backend**: FastAPI, Uvicorn, Pydantic v2, Pydantic Settings
- **Frontend**: Streamlit, Plotly, Custom CSS & Inline SVG
- **Testing & Deployment**: Pytest, HTTPX, Docker, Docker Compose, Render (`render.yaml`), Streamlit Community Cloud

---

## Actual Model Evaluation Results (Synthetic Data)

### 5-Fold Stratified CV (Training Split, n = 1,600)

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.6713 | 0.6885 | 0.7212 | 0.7036 | 0.7309 |
| **Random Forest (Selected)** | **0.6962** | **0.7174** | **0.7293** | **0.7229** | **0.7607** |

### Independent Holdout Test Set (n = 400) — Generalization Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Production)** | **0.6650** | **0.7219** | **0.6221** | **0.6683** | **0.7442** | **0.2070** |
| Logistic Regression | 0.6625 | 0.7050 | 0.6498 | 0.6763 | 0.7328 | 0.2087 |

### 30-Case Scenario Sanity Check (`data/evaluation_cases.csv`)

- **Accuracy**: `100.0%` (`30 / 30`) | **Precision**: `1.0000` | **Recall**: `1.0000` | **ROC-AUC**: `1.0000`
- **Audit Note**: These 30 cases were authored as clear prototypical high/low/boundary scenarios (subject to scenario selection bias), so `66.50%` accuracy / `0.7442` ROC-AUC on the 400-row holdout split is the true generalization metric.

---

## Dashboard Screenshots

![LeadIQ Overview](reports/figures/aurora_overview.png)
![LeadIQ Score a Lead](reports/figures/aurora_score_lead.png)
![LeadIQ Lead Management](reports/figures/aurora_lead_management.png)
![LeadIQ Analytics](reports/figures/aurora_analytics.png)
![LeadIQ Model Performance](reports/figures/aurora_model_performance.png)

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

## Testing

```bash
pytest -v
```
All **13 / 13 tests** pass across `tests/test_model.py`, `tests/test_api.py`, and `tests/test_validation.py`.

---

## Cost & Performance Analysis

- **External LLM API Cost**: **$0.00 per 100 requests** (pure local Scikit-learn + SHAP inference).
- **Measured Single-Request Latency**: `76.695 ms` average (`13.0 req/sec` sequential).
- **Infrastructure Cost Estimate**: Assuming a $7/month starter CPU container (`~$0.0000027/sec`), 100 sequential requests cost `~$0.000021` in compute.

---

## Deployment

- **Docker Compose (Local)**:
  ```bash
  docker compose up --build
  ```
- **Render (FastAPI Backend)**: Blueprint provided in `render.yaml` (`uvicorn app.main:app --host 0.0.0.0 --port $PORT`). Set `FRONTEND_ORIGIN` to your Streamlit Cloud URL.
- **Streamlit Community Cloud**: Point to `dashboard/streamlit_app.py` and set `BACKEND_URL` in Streamlit Secrets to your deployed Render API URL.

---

## Assumptions, Limitations & Future Improvements

- **Business Assumptions**: `80–100` = `Hot (Call today)`, `50–79` = `Warm (Send fee details)`, `0–49` = `Cold (Follow up in 3 days)`. Configurable via `.env`.
- **Limitations**: Synthetic dataset (`54.25%` base rate) does not capture real-world CRM class imbalance (10–25%), missing fields, counselor skill confounding, or exam-season drift.
- **Future Work**: PostgreSQL persistence, scheduled retraining + PSI drift alerts, and randomized exploration on 5% of Cold leads.
