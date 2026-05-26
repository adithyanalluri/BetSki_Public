from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


# Project root
PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

# Load local/EC2 .env values before any module-level settings are evaluated.
# Existing process environment values still take precedence, which keeps this
# safe for production managers such as systemd.
DOTENV_LOADED = load_dotenv(ENV_PATH)


def _env_bool(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: str) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return int(default)


def _env_csv(name: str) -> list[str]:
    raw_value = os.getenv(name, "")
    values = []
    for item in raw_value.split(","):
        value = item.strip().rstrip("/")
        if value:
            values.append(value)
    return values


def _unique_values(values: list[str]) -> list[str]:
    unique = []
    seen = set()
    for value in values:
        if value not in seen:
            unique.append(value)
            seen.add(value)
    return unique

# Data directories
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTIONS_DATA_DIR = DATA_DIR / "predictions"
PREDICTIONS_DIR = PREDICTIONS_DATA_DIR
LATEST_WITH_ODDS_FILE = PREDICTIONS_DIR / "latest_with_odds.json"
ODDS_DATA_DIR = DATA_DIR / "odds"
ODDS_SNAPSHOTS_DIR = ODDS_DATA_DIR / "odds_snapshots"
LATEST_ODDS_FILE = ODDS_DATA_DIR / "latest_odds.json"
RAW_ODDS_SNAPSHOT_FILE = RAW_DATA_DIR / "odds_snapshot.json"

# Artifact directories
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model.pkl"
CALIBRATED_MODEL_PATH = ARTIFACTS_DIR / "calibrated_model.pkl"
SCALER_PATH = ARTIFACTS_DIR / "scaler.pkl"
FEATURE_COLUMNS_PATH = ARTIFACTS_DIR / "feature_columns.json"

# App / source directories
SRC_DIR = PROJECT_ROOT / "src"
APP_DIR = PROJECT_ROOT / "app"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

# Frontend CORS settings
LOCAL_FRONTEND_ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:3001",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:3001",
]
FRONTEND_ALLOWED_ORIGINS = _unique_values(
    LOCAL_FRONTEND_ALLOWED_ORIGINS + _env_csv("FRONTEND_ALLOWED_ORIGINS")
)

# Admin endpoint security
ADMIN_API_KEY = os.getenv("ADMIN_API_KEY", "").strip()
DISABLE_ADMIN_REFRESH = _env_bool("DISABLE_ADMIN_REFRESH", "false")

# External API settings
NBA_API_TIMEOUT_SECONDS = _env_int("NBA_API_TIMEOUT_SECONDS", "30")
NBA_API_MAX_ATTEMPTS = _env_int("NBA_API_MAX_ATTEMPTS", "3")
ODDS_API_KEY = os.getenv("ODDS_API_KEY", "").strip()
ODDS_API_BASE_URL = os.getenv(
    "ODDS_API_BASE_URL",
    "https://api.the-odds-api.com/v4",
).rstrip("/")
ODDS_API_TIMEOUT_SECONDS = _env_int("ODDS_API_TIMEOUT_SECONDS", "10")
ODDS_API_REGION = os.getenv("ODDS_API_REGION", "us").strip()
ODDS_API_MARKETS = os.getenv("ODDS_API_MARKETS", "h2h").strip()
ODDS_SPORT_KEY = os.getenv(
    "ODDS_SPORT_KEY",
    os.getenv("ODDS_API_SPORT_KEY", "basketball_nba"),
).strip()
ODDS_API_SPORT_KEY = ODDS_SPORT_KEY

# Optional S3 storage settings
USE_S3_STORAGE = _env_bool("USE_S3_STORAGE", "false")
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")
S3_BUCKET_NAME = os.getenv("S3_BUCKET_NAME", "")
S3_RAW_PREFIX = os.getenv("S3_RAW_PREFIX", "data/raw")
S3_PROCESSED_PREFIX = os.getenv("S3_PROCESSED_PREFIX", "data/processed")
S3_PREDICTIONS_PREFIX = os.getenv("S3_PREDICTIONS_PREFIX", "data/predictions")
S3_ARTIFACTS_PREFIX = os.getenv("S3_ARTIFACTS_PREFIX", "artifacts")
S3_CONNECT_TIMEOUT_SECONDS = _env_int("S3_CONNECT_TIMEOUT_SECONDS", "2")
S3_READ_TIMEOUT_SECONDS = _env_int("S3_READ_TIMEOUT_SECONDS", "3")
S3_MAX_ATTEMPTS = _env_int("S3_MAX_ATTEMPTS", "1")
