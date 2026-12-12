# LeadIQ System Architecture

## Overview

LeadIQ follows a clean, decoupled three-layer architecture:
1. **ML Training & Evaluation Pipeline** (`scripts/`): Reproducible synthetic data generation, EDA, 5-fold cross-validated model selection, calibration assessment, and Joblib serialization.
2. **FastAPI Inference Service** (`app/`): Loads the serialized model bundle once at startup, validates requests with Pydantic, scores leads (`0–100`), computes exact feature-level explanations (`explainer.py`), and exposes REST + Swagger endpoints.
3. **Streamlit SaaS Dashboard** (`dashboard/`): Consumes the FastAPI endpoints over HTTP (no duplicated ML logic) to provide executive KPIs, single/batch scoring, lead prioritization, interactive Plotly analytics, and model performance diagnostics.

```mermaid
flowchart LR
    A[scripts/generate_dataset.py] --> B[(data/student_enquiries.csv)]
    B --> C[scripts/run_eda.py]
    B --> D[scripts/train_model.py]
    D --> E[(models/lead_scoring_model.joblib)]
    D --> F[(reports/training_metrics.json)]
    E --> G[scripts/evaluate_model.py]
    H[(data/evaluation_cases.csv)] --> G
    G --> I[(reports/metrics.json)]

    E --> J[FastAPI Backend\napp/main.py]
    I --> J
    J -->|REST JSON\n/health /predict /enquiries| K[Aurora AI Streamlit App\ndashboard/streamlit_app.py]
    U[Admissions Counselor] -->|Browser| K
```

## Key Design Decisions

- **No LLM Dependency**: Zero external API keys or per-token costs; deterministic, low-latency local inference.
- **No Data Leakage**: All features (`course`, `source`, `response_time_hours`, `number_of_followups`, `location`) are known at scoring time; the 20% holdout test set is never touched during model selection.
- **Mathematically Faithful Explanations**: Uses exact additive log-odds contributions (`(x - baseline) * coef`) over `SplineTransformer` basis functions, one-hot categoricals, binary indicators, and `source × course` interactions, aggregated back to the 5 original features.
