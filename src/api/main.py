from __future__ import annotations

import json
import logging
import secrets
from functools import lru_cache
from typing import Any

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from config import (
    ADMIN_API_KEY,
    DISABLE_ADMIN_REFRESH,
    DOTENV_LOADED,
    ENV_PATH,
    FRONTEND_ALLOWED_ORIGINS,
    RAW_DATA_DIR,
    S3_BUCKET_NAME,
    USE_S3_STORAGE,
)
from src.jobs.daily_update_predictions import run_daily_update
from src.evaluation.backtester import (
    backtest_from_store,
    load_saved_backtest,
)
from src.evaluation.model_evaluator import (
    evaluate_from_store,
    load_saved_evaluation,
)
from src.predictions.prediction_store import PredictionStore, load_latest_with_odds
from src.services.future_prediction_service import (
    FUTURE_FEATURES_FILE,
    METADATA_COLUMNS,
    FuturePredictionService,
)
from src.services.prediction_service import PredictionService
from src.services.storage_service import StorageService


logger = logging.getLogger(__name__)
COMPLETED_PAST_RESULTS = {"hit", "miss"}

app = FastAPI(
    title="BetSki API",
    description="API for NBA game prediction and betting risk analysis.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def log_storage_config() -> None:
    mode = "S3" if USE_S3_STORAGE else "LOCAL"
    bucket = S3_BUCKET_NAME if S3_BUCKET_NAME else "(not configured)"
    print("Loaded CORS origins:", FRONTEND_ALLOWED_ORIGINS)
    print(f"BetSki storage config: mode={mode}, bucket={bucket}, dotenv={DOTENV_LOADED}")
    if DISABLE_ADMIN_REFRESH:
        print("Admin prediction refresh is disabled for this process.")
    logger.info(
        "BetSki storage config: mode=%s, bucket=%s, dotenv_loaded=%s, env_path=%s, "
        "admin_refresh_disabled=%s",
        mode,
        bucket,
        DOTENV_LOADED,
        ENV_PATH,
        DISABLE_ADMIN_REFRESH,
    )


class HealthResponse(BaseModel):
    status: str


class PredictRequest(BaseModel):
    game_id: str


class PredictResponse(BaseModel):
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    home_win_probability: float
    away_win_probability: float
    predicted_winner: str
    risk_score: int
    risk_level: str
    reasons: list[str]


class UpcomingGameResponse(BaseModel):
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    season: str
    status: str


class FuturePredictRequest(BaseModel):
    game_id: str


class FuturePredictResponse(BaseModel):
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    home_win_probability: float
    away_win_probability: float
    predicted_winner: str
    risk_score: int
    risk_level: str
    reasons: list[str]


class DemoPredictResponse(BaseModel):
    status: str
    prediction: dict[str, Any] | None = None
    risk_score: int | None = None
    source: str
    error: str | None = None


class PastPredictionResponse(BaseModel):
    game_id: str
    game_date: str
    home_team: str
    away_team: str
    home_points: int
    away_points: int
    home_win_probability: float
    away_win_probability: float
    predicted_winner: str
    actual_winner: str
    result: str
    risk_score: int
    risk_level: str
    reasons: list[str]


class PredictionListResponse(BaseModel):
    status: str
    last_updated: str | None = None
    generated_at: str | None = None
    data_cutoff_date: str | None = None
    source: str
    odds_enriched: bool | None = None
    games_count: int
    upcoming_games_count: int | None = None
    past_games_count: int | None = None
    hit_count: int | None = None
    miss_count: int | None = None
    hit_rate: float | None = None
    future_features_mode: str | None = None
    future_features_todo: str | None = None
    predictions: list[dict[str, Any]]


class PredictionStatusResponse(BaseModel):
    status: str
    last_updated: str | None = None
    generated_at: str | None = None
    data_cutoff_date: str | None = None
    source: str
    games_count: int
    upcoming_games_count: int | None = None
    past_games_count: int | None = None
    future_features_mode: str | None = None
    future_features_rows: int | None = None
    stale_future_rows_filtered: int | None = None
    future_features_todo: str | None = None


class LatestWithOddsResponse(BaseModel):
    status: str
    count: int
    predictions: list[dict[str, Any]]
    note: str


class RefreshPredictionResponse(BaseModel):
    status: str
    data: dict[str, Any] | None = None
    predictions: dict[str, Any]


@lru_cache(maxsize=1)
def get_prediction_service() -> PredictionService:
    return PredictionService()


@lru_cache(maxsize=1)
def get_future_prediction_service() -> FuturePredictionService:
    return FuturePredictionService()


def is_completed_past_prediction(prediction: dict[str, Any]) -> bool:
    result = str(prediction.get("result") or "").strip().lower()
    return result in COMPLETED_PAST_RESULTS


def verify_admin_api_key(x_admin_key: str | None) -> None:
    if not ADMIN_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin refresh endpoint is not configured.",
        )

    if not x_admin_key or not secrets.compare_digest(x_admin_key, ADMIN_API_KEY):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid admin key.",
        )


def load_prediction_artifact_response(kind: str) -> dict[str, Any]:
    store = PredictionStore()
    status_payload, status_source = store.load_status()
    odds_enriched = False

    if kind == "latest":
        try:
            predictions, prediction_source = store.load_latest_with_odds()
            odds_enriched = True
        except FileNotFoundError:
            predictions, prediction_source = store.load_latest()
    elif kind == "past":
        predictions, prediction_source = store.load_past()
        predictions = [
            prediction
            for prediction in predictions
            if is_completed_past_prediction(prediction)
        ]
    else:
        raise ValueError(f"Unsupported prediction artifact kind: {kind}")

    hits = sum(1 for prediction in predictions if prediction.get("result") == "Hit")
    misses = sum(1 for prediction in predictions if prediction.get("result") == "Miss")
    completed_count = hits + misses
    source = "S3" if "S3" in {status_source, prediction_source} else "LOCAL"
    return {
        "status": status_payload.get("status", "success"),
        "last_updated": status_payload.get("last_updated"),
        "generated_at": status_payload.get("generated_at"),
        "data_cutoff_date": status_payload.get("data_cutoff_date"),
        "source": source,
        "odds_enriched": odds_enriched,
        "games_count": len(predictions),
        "upcoming_games_count": status_payload.get("upcoming_games_count"),
        "past_games_count": status_payload.get("past_games_count"),
        "hit_count": hits if kind == "past" else None,
        "miss_count": misses if kind == "past" else None,
        "hit_rate": hits / completed_count if kind == "past" and completed_count else None,
        "future_features_mode": status_payload.get("future_features_mode"),
        "future_features_todo": status_payload.get("future_features_todo"),
        "predictions": predictions,
    }


def load_model_evaluation_response() -> dict[str, Any]:
    saved_payload = load_saved_evaluation()
    if saved_payload is not None:
        return {**saved_payload, "served_from": "saved_json"}

    payload = evaluate_from_store()
    return {**payload, "served_from": "computed"}


def load_model_backtest_response() -> dict[str, Any]:
    saved_payload = load_saved_backtest()
    if saved_payload is not None:
        return {**saved_payload, "served_from": "saved_json"}

    payload = backtest_from_store()
    return {**payload, "served_from": "computed"}


def load_upcoming_games() -> list[dict[str, Any]]:
    storage = StorageService()
    future_features_path = storage.load_file(str(FUTURE_FEATURES_FILE), "processed")
    print(f"Upcoming games loaded from {storage.last_load_source}: {future_features_path}")

    if not future_features_path.exists():
        raise FileNotFoundError(f"Future feature dataset not found: {future_features_path}")

    future_features = pd.read_csv(future_features_path, dtype={"game_id": str})
    missing_columns = set(METADATA_COLUMNS).difference(future_features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Future feature dataset is missing upcoming columns: {missing}")

    upcoming = future_features.loc[:, METADATA_COLUMNS].copy()
    upcoming["game_date"] = pd.to_datetime(
        upcoming["game_date"],
        errors="coerce",
    ).dt.date.astype(str)

    if upcoming[METADATA_COLUMNS].isna().any().any():
        missing_counts = upcoming[METADATA_COLUMNS].isna().sum()
        missing_counts = missing_counts[missing_counts > 0]
        raise ValueError(
            "Future feature dataset contains missing upcoming values:\n"
            f"{missing_counts.to_string()}"
        )

    return upcoming.sort_values(["game_date", "game_id"]).to_dict(orient="records")


def load_demo_sample() -> tuple[dict[str, Any], str]:
    storage = StorageService()
    sample_path = storage.load_file(str(RAW_DATA_DIR / "sample_input.json"), "raw")
    print(f"Demo sample input loaded from {storage.last_load_source}: {sample_path}")

    with sample_path.open("r", encoding="utf-8") as file:
        sample = json.load(file)

    if not isinstance(sample, dict) or not sample.get("game_id"):
        raise ValueError("sample_input.json must contain a game_id.")

    return sample, storage.last_load_source


def load_past_predictions(limit: int = 8) -> list[dict[str, Any]]:
    service = get_prediction_service()
    required_columns = {"home_points", "away_points", "home_win"}
    missing_columns = required_columns.difference(service.features.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Historical feature dataset is missing columns: {missing}")

    limit = max(1, min(limit, 25))
    games = service.features.copy()
    games["game_date"] = pd.to_datetime(games["game_date"], errors="coerce")
    games = games.dropna(subset=["game_date"])
    games = games.sort_values(["game_date", "game_id"], ascending=False).head(limit)

    past_predictions = []
    for game in games.to_dict(orient="records"):
        prediction = service.predict_by_game_id(str(game["game_id"]))
        actual_winner = (
            str(game["home_team"])
            if int(game["home_win"]) == 1
            else str(game["away_team"])
        )

        past_predictions.append(
            {
                **prediction,
                "home_points": int(game["home_points"]),
                "away_points": int(game["away_points"]),
                "actual_winner": actual_winner,
                "result": (
                    "Hit"
                    if prediction["predicted_winner"] == actual_winner
                    else "Miss"
                ),
            }
        )

    return past_predictions


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> dict[str, Any]:
    try:
        service = get_prediction_service()
        return service.predict_by_game_id(request.game_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed.",
        ) from exc


@app.get("/upcoming", response_model=list[UpcomingGameResponse])
def upcoming() -> list[dict[str, Any]]:
    try:
        return load_upcoming_games()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load upcoming games.",
        ) from exc


@app.post("/predict-future", response_model=FuturePredictResponse)
def predict_future(request: FuturePredictRequest) -> dict[str, Any]:
    try:
        service = get_future_prediction_service()
        return service.predict_by_game_id(request.game_id)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        detail = str(exc)
        status_code = (
            status.HTTP_404_NOT_FOUND
            if "not found" in detail
            else status.HTTP_500_INTERNAL_SERVER_ERROR
        )
        raise HTTPException(
            status_code=status_code,
            detail=detail,
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Future prediction failed.",
        ) from exc


@app.get("/past-predictions", response_model=list[PastPredictionResponse])
def past_predictions(limit: int = 8) -> list[dict[str, Any]]:
    try:
        return load_past_predictions(limit=limit)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load past predictions.",
        ) from exc


@app.get("/predictions/latest", response_model=PredictionListResponse)
def latest_predictions() -> dict[str, Any]:
    try:
        return load_prediction_artifact_response("latest")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load latest prediction artifacts.",
        ) from exc


@app.get("/predictions/latest-with-odds", response_model=LatestWithOddsResponse)
def latest_predictions_with_odds() -> dict[str, Any]:
    try:
        rows = load_latest_with_odds()
        return {
            "status": "success",
            "count": len(rows),
            "predictions": rows,
            "note": "Experimental model-vs-market edge. Not financial advice.",
        }
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load latest predictions with odds.",
        ) from exc


@app.get("/predictions/past", response_model=PredictionListResponse)
def prediction_history() -> dict[str, Any]:
    try:
        return load_prediction_artifact_response("past")
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load past prediction artifacts.",
        ) from exc


@app.get("/predictions/status", response_model=PredictionStatusResponse)
def prediction_status() -> dict[str, Any]:
    try:
        status_payload, source = PredictionStore().load_status()
        return {
            "status": status_payload.get("status", "success"),
            "last_updated": status_payload.get("last_updated"),
            "generated_at": status_payload.get("generated_at"),
            "data_cutoff_date": status_payload.get("data_cutoff_date"),
            "source": source,
            "games_count": int(status_payload.get("games_count", 0)),
            "upcoming_games_count": status_payload.get("upcoming_games_count"),
            "past_games_count": status_payload.get("past_games_count"),
            "future_features_mode": status_payload.get("future_features_mode"),
            "future_features_rows": status_payload.get("future_features_rows"),
            "stale_future_rows_filtered": status_payload.get(
                "stale_future_rows_filtered"
            ),
            "future_features_todo": status_payload.get("future_features_todo"),
        }
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load prediction status.",
        ) from exc


@app.get("/model/evaluation")
def model_evaluation() -> dict[str, Any]:
    try:
        return load_model_evaluation_response()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Insufficient prediction history for model evaluation: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load model evaluation.",
        ) from exc


@app.get("/model/backtest")
def model_backtest() -> dict[str, Any]:
    try:
        return load_model_backtest_response()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Insufficient prediction history for model backtest: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load model backtest.",
        ) from exc


@app.post("/admin/refresh-predictions", response_model=RefreshPredictionResponse)
def refresh_predictions(
    skip_data_refresh: bool = False,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> dict[str, Any]:
    verify_admin_api_key(x_admin_key)
    if DISABLE_ADMIN_REFRESH:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Admin refresh is disabled for this deployment. "
                "Run scripts/run_daily_update.sh from a local or CI update worker."
            ),
        )

    try:
        summary = run_daily_update(skip_data_refresh=skip_data_refresh)
        get_prediction_service.cache_clear()
        get_future_prediction_service.cache_clear()
        return summary
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction refresh failed: {exc}",
        ) from exc


@app.get("/demo/predict", response_model=DemoPredictResponse)
def demo_predict() -> dict[str, Any]:
    try:
        sample, sample_source = load_demo_sample()
        service = get_prediction_service()
        prediction = service.predict_by_game_id(str(sample["game_id"]))
        source = "S3" if USE_S3_STORAGE else "LOCAL"
        print(f"Demo prediction model/data loaded from {service.storage.last_load_source}")

        return {
            "status": "success",
            "prediction": {
                "game_id": prediction["game_id"],
                "game_date": prediction["game_date"],
                "home_team": prediction["home_team"],
                "away_team": prediction["away_team"],
                "home_win_probability": prediction["home_win_probability"],
                "away_win_probability": prediction["away_win_probability"],
                "predicted_winner": prediction["predicted_winner"],
            },
            "risk_score": prediction["risk_score"],
            "source": source,
        }
    except FileNotFoundError as exc:
        return {
            "status": "error",
            "prediction": None,
            "risk_score": None,
            "source": "LOCAL",
            "error": f"Required demo file or model artifact was not found: {exc}",
        }
    except ValueError as exc:
        return {
            "status": "error",
            "prediction": None,
            "risk_score": None,
            "source": "LOCAL",
            "error": str(exc),
        }
    except Exception:
        return {
            "status": "error",
            "prediction": None,
            "risk_score": None,
            "source": "LOCAL",
            "error": "Demo prediction failed.",
        }
