from __future__ import annotations

import pytest

from src.odds import enrich_predictions_with_odds as enrichment


class FakePredictionStore:
    def __init__(self, predictions: list[dict]) -> None:
        self.predictions = predictions

    def load_latest(self) -> tuple[list[dict], str]:
        return self.predictions, "LOCAL"


def test_enrich_latest_predictions_with_odds_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions = [
        {
            "game_id": "game-1",
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
        }
    ]
    raw_odds = [{"raw": "odds"}]
    normalized_odds = [
        {
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": 110,
        },
        {
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "home_odds": 120,
            "away_odds": -140,
        }
    ]
    saved_payloads = []

    monkeypatch.setattr(
        enrichment,
        "PredictionStore",
        lambda: FakePredictionStore(predictions),
    )
    monkeypatch.setattr(enrichment, "load_latest_odds", lambda: raw_odds)
    monkeypatch.setattr(
        enrichment,
        "normalize_odds_response",
        lambda odds: normalized_odds,
    )
    monkeypatch.setattr(
        enrichment,
        "save_latest_with_odds",
        lambda payload: saved_payloads.append(payload),
    )

    result = enrichment.enrich_latest_predictions_with_odds()

    assert len(result) == 1
    assert result[0]["game_id"] == "game-1"
    assert result[0]["sportsbook"] == "FanDuel"
    assert result[0]["sportsbook_count"] == 2
    assert result[0]["available_sportsbooks"] == ["DraftKings", "FanDuel"]
    assert result[0]["market_adjusted_home_probability"] is not None
    assert saved_payloads == [result]


def test_enrich_latest_predictions_with_odds_missing_predictions_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    saved_payloads = []

    monkeypatch.setattr(
        enrichment,
        "PredictionStore",
        lambda: FakePredictionStore([]),
    )
    monkeypatch.setattr(enrichment, "load_latest_odds", lambda: [{"raw": "odds"}])
    monkeypatch.setattr(
        enrichment,
        "save_latest_with_odds",
        lambda payload: saved_payloads.append(payload),
    )

    result = enrichment.enrich_latest_predictions_with_odds()

    assert result == []
    assert saved_payloads == [[]]


def test_enrich_latest_predictions_with_odds_missing_odds_returns_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    predictions = [
        {
            "game_id": "game-1",
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
        }
    ]
    saved_payloads = []

    monkeypatch.setattr(
        enrichment,
        "PredictionStore",
        lambda: FakePredictionStore(predictions),
    )
    monkeypatch.setattr(enrichment, "load_latest_odds", lambda: [])
    monkeypatch.setattr(
        enrichment,
        "save_latest_with_odds",
        lambda payload: saved_payloads.append(payload),
    )

    result = enrichment.enrich_latest_predictions_with_odds()

    assert len(result) == 1
    assert result[0]["game_id"] == "game-1"
    assert result[0]["odds_available"] is False
    assert saved_payloads == [result]
