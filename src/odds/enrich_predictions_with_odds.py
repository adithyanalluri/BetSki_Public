from __future__ import annotations

from src.odds.compare_model_to_market import (
    enrich_predictions_with_odds,
)
from src.odds.normalize_odds import normalize_odds_response
from src.odds.odds_store import load_latest_odds
from src.predictions.prediction_store import PredictionStore, save_latest_with_odds


def enrich_latest_predictions_with_odds() -> list[dict]:
    """Create a local latest predictions artifact enriched with sportsbook odds."""
    predictions, _ = PredictionStore().load_latest()
    if not predictions:
        save_latest_with_odds([])
        return []

    try:
        raw_odds = load_latest_odds()
        normalized_odds = normalize_odds_response(raw_odds) if raw_odds else []
        predictions_with_odds = enrich_predictions_with_odds(
            predictions,
            normalized_odds,
        )
    except Exception as exc:  # noqa: BLE001
        predictions_with_odds = enrich_predictions_with_odds(
            predictions,
            [],
            unavailable_reason=f"odds enrichment failed: {exc}",
        )

    save_latest_with_odds(predictions_with_odds)
    return predictions_with_odds
