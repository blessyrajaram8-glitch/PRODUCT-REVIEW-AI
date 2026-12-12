"""Application configuration settings."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BASE_DIR.parent

load_dotenv(BASE_DIR / ".env")

APP_NAME = os.getenv("APP_NAME", "AI-Powered Product Review Analysis")
APP_ENV = os.getenv("APP_ENV", "development")
HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8000"))

DEFAULT_DB_PATH = BASE_DIR / "review_analysis.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB_PATH.as_posix()}")

RAW_CORS = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS = [origin.strip() for origin in RAW_CORS.split(",") if origin.strip()]

ENABLE_TRANSFORMER = os.getenv("ENABLE_TRANSFORMER", "false").lower() in ("1", "true", "yes")
TRANSFORMER_MODEL_NAME = os.getenv(
    "TRANSFORMER_MODEL_NAME",
    "distilbert-base-uncased-finetuned-sst-2-english",
)
TRANSFORMER_LOCAL_ONLY = os.getenv("TRANSFORMER_LOCAL_ONLY", "false").lower() in ("1", "true", "yes")

ARTIFACTS_DIR = BASE_DIR / "app" / "ml" / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

SAMPLE_DATA_PATH = PROJECT_ROOT / "data" / "sample_reviews.csv"
