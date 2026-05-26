from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import config
from src.evaluation.metrics import (
    accuracy,
    brier_score,
    log_loss,
    market_confidence,
    market_favorite,
    mean,
    model_pick_probability,
    safe_float,
    summarize_confidence_buckets,
    summarize_risk_levels,
)
from src.predictions.prediction_store import PredictionStore


EASTERN = ZoneInfo("America/New_York")
EVALUATION_VERSION = "2026-05-19.1"
EVALUATION_DIR = config.DATA_DIR / "evaluation"
MODEL_EVALUATION_FILE = EVALUATION_DIR / "model_evaluation.json"
COMPLETED_RESULTS = {"hit", "miss"}


def load_past_predictions(store: PredictionStore | None = None) -> list[dict[str, Any]]:
    store = store or PredictionStore()
    predictions, _ = store.load_past()
    return predictions


def completed_prediction_rows(
    predictions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    completed = []
    skipped = {
        "non_object_rows": 0,
        "incomplete_results": 0,
        "missing_required_fields": 0,
    }
    required = {
        "home_team",
        "away_team",
        "predicted_winner",
        "actual_winner",
        "home_win_probability",
        "away_win_probability",
    }

    for row in predictions:
        if not isinstance(row, dict):
            skipped["non_object_rows"] += 1
            continue

        result = str(row.get("result") or "").strip().lower()
        if result not in COMPLETED_RESULTS:
            skipped["incomplete_results"] += 1
            continue

        if required.difference(row):
            skipped["missing_required_fields"] += 1
            continue

        completed.append(row)

    return completed, skipped


def evaluate_predictions(predictions: list[dict[str, Any]]) -> dict[str, Any]:
    completed, skipped = completed_prediction_rows(predictions)
    market_rows = [row for row in completed if market_favorite(row) is not None]
    model_correct = [
        row.get("predicted_winner") == row.get("actual_winner")
        for row in completed
    ]
    sportsbook_correct = [
        market_favorite(row) == row.get("actual_winner")
        for row in market_rows
    ]

    agreement_rows = [
        row
        for row in market_rows
        if row.get("predicted_winner") == market_favorite(row)
    ]
    disagreement_rows = [
        row
        for row in market_rows
        if row.get("predicted_winner") != market_favorite(row)
    ]

    return {
        "status": "success" if completed else "insufficient_data",
        "evaluation_version": EVALUATION_VERSION,
        "generated_at": datetime.now(EASTERN).replace(microsecond=0).isoformat(),
        "source": "past_predictions",
        "total_rows_loaded": len(predictions),
        "total_completed_predictions": len(completed),
        "skipped_rows": skipped,
        "market_coverage": {
            "rows_with_market_probabilities": len(market_rows),
            "rows_missing_market_probabilities": len(completed) - len(market_rows),
        },
        "core_metrics": {
            "model_accuracy": accuracy(model_correct),
            "sportsbook_favorite_accuracy": accuracy(sportsbook_correct),
            "model_vs_sportsbook_agreement_rate": (
                len(agreement_rows) / len(market_rows) if market_rows else None
            ),
            "model_accuracy_when_agreeing_with_sportsbook": accuracy(
                row.get("predicted_winner") == row.get("actual_winner")
                for row in agreement_rows
            ),
            "model_accuracy_when_disagreeing_with_sportsbook": accuracy(
                row.get("predicted_winner") == row.get("actual_winner")
                for row in disagreement_rows
            ),
            "average_model_confidence": mean(
                confidence
                for row in completed
                if (confidence := model_pick_probability(row)) is not None
            ),
            "average_sportsbook_implied_confidence": mean(
                confidence
                for row in market_rows
                if (confidence := market_confidence(row)) is not None
            ),
            "brier_score": brier_score(completed),
            "log_loss": log_loss(completed),
        },
        "risk_level_metrics": summarize_risk_levels(completed),
        "confidence_bucket_metrics": summarize_confidence_buckets(completed),
        "market_comparison": build_market_comparison_rows(market_rows),
    }


def build_market_comparison_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    comparison_rows = []
    for row in rows:
        favorite = market_favorite(row)
        if favorite is None:
            continue
        comparison_rows.append(
            {
                "game_id": row.get("game_id"),
                "game_date": row.get("game_date"),
                "home_team": row.get("home_team"),
                "away_team": row.get("away_team"),
                "model_pick": row.get("predicted_winner"),
                "sportsbook_favorite": favorite,
                "actual_winner": row.get("actual_winner"),
                "model_correct": row.get("predicted_winner") == row.get("actual_winner"),
                "sportsbook_correct": favorite == row.get("actual_winner"),
                "edge_percentage": _edge_percentage(row),
                "value_side": row.get("value_side"),
                "value_rating": row.get("value_rating"),
            }
        )
    return comparison_rows


def _edge_percentage(row: dict[str, Any]) -> float | None:
    edge = row.get("value_edge", row.get("model_edge"))
    number = safe_float(edge)
    if number is None:
        return None
    return number * 100


def evaluate_from_store(store: PredictionStore | None = None) -> dict[str, Any]:
    return evaluate_predictions(load_past_predictions(store=store))


def save_evaluation(
    payload: dict[str, Any],
    output_path: Path = MODEL_EVALUATION_FILE,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return output_path


def load_saved_evaluation(
    path: Path = MODEL_EVALUATION_FILE,
) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise ValueError(f"Evaluation file must contain an object: {path}")
    return payload

