"""Application configuration loaded from environment variables."""

from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LeadIQ"
    app_env: str = "development"
    log_level: str = "INFO"
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    max_batch_size: int = 500

    # Business assumption thresholds for lead categories (0-100)
    hot_threshold: int = 80
    warm_threshold: int = 50

    backend_url: str = "http://127.0.0.1:8000"
    cors_origins: list[str] = [
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ]
    frontend_origin: str | None = None

    model_path: Path = BASE_DIR / "models" / "lead_scoring_model.joblib"
    metrics_path: Path = BASE_DIR / "reports" / "metrics.json"
    dataset_path: Path = BASE_DIR / "data" / "student_enquiries.csv"


settings = Settings()
