from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

import config
from src.api import main as api_main
from src.predictions import prediction_store


client = TestClient(api_main.app)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_status(predictions_dir: Path) -> None:
    _write_json(
        predictions_dir / "last_updated.json",
        {
            "status": "success",
            "last_updated": "2026-05-19T10:00:00-04:00",
            "generated_at": "2026-05-19T10:00:00-04:00",
            "data_cutoff_date": "2026-05-19",
            "upcoming_games_count": 1,
            "past_games_count": 25,
            "future_features_mode": "live",
        },
    )


def test_latest_predictions_prefers_latest_with_odds_when_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    predictions_dir = tmp_path / "predictions"
    monkeypatch.setattr(config, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(prediction_store, "PREDICTIONS_DIR", predictions_dir)

    plain_predictions = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
        }
    ]
    odds_predictions = [
        {
            **plain_predictions[0],
            "sportsbook": "DraftKings",
            "home_odds": -140,
            "away_odds": 120,
            "market_home_probability": 0.562,
            "market_adjusted_home_probability": 0.589,
            "odds_available": True,
        }
    ]
    _write_status(predictions_dir)
    _write_json(predictions_dir / "latest_predictions.json", plain_predictions)
    _write_json(predictions_dir / "latest_with_odds.json", odds_predictions)

    response = client.get("/predictions/latest")

    assert response.status_code == 200
    payload = response.json()
    assert payload["odds_enriched"] is True
    assert payload["games_count"] == 1
    assert payload["predictions"] == odds_predictions
    assert payload["predictions"][0]["sportsbook"] == "DraftKings"
    assert payload["predictions"][0]["market_adjusted_home_probability"] == 0.589


def test_latest_predictions_falls_back_when_latest_with_odds_missing(
    tmp_path: Path,
    monkeypatch,
) -> None:
    predictions_dir = tmp_path / "predictions"
    monkeypatch.setattr(config, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(prediction_store, "PREDICTIONS_DIR", predictions_dir)

    plain_predictions = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
        }
    ]
    _write_status(predictions_dir)
    _write_json(predictions_dir / "latest_predictions.json", plain_predictions)

    response = client.get("/predictions/latest")

    assert response.status_code == 200
    payload = response.json()
    assert payload["odds_enriched"] is False
    assert payload["games_count"] == 1
    assert payload["predictions"] == plain_predictions
    assert "sportsbook" not in payload["predictions"][0]


def test_latest_predictions_preserves_storage_source_metadata(monkeypatch) -> None:
    odds_predictions = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "home_odds": -135,
            "market_adjusted_home_probability": 0.58,
        }
    ]

    class FakePredictionStore:
        def load_status(self):
            return (
                {
                    "status": "success",
                    "last_updated": "2026-05-19T10:00:00-04:00",
                    "generated_at": "2026-05-19T10:00:00-04:00",
                    "data_cutoff_date": "2026-05-19",
                    "upcoming_games_count": 1,
                    "past_games_count": 25,
                    "future_features_mode": "live",
                },
                "S3",
            )

        def load_latest_with_odds(self):
            return odds_predictions, "S3"

        def load_latest(self):
            raise AssertionError("latest fallback should not be used")

    monkeypatch.setattr(api_main, "PredictionStore", FakePredictionStore)

    response = client.get("/predictions/latest")

    assert response.status_code == 200
    payload = response.json()
    assert payload["source"] == "S3"
    assert payload["odds_enriched"] is True
    assert payload["predictions"] == odds_predictions


def test_latest_with_odds_returns_enriched_predictions(monkeypatch) -> None:
    rows = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "model_edge": 0.04,
        },
        {
            "game_id": "game-2",
            "home_team": "NYK",
            "away_team": "MIA",
            "sportsbook": "FanDuel",
            "model_edge": -0.02,
        },
    ]
    monkeypatch.setattr(api_main, "load_latest_with_odds", lambda: rows)

    response = client.get("/predictions/latest-with-odds")

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "count": 2,
        "predictions": rows,
        "note": "Experimental model-vs-market edge. Not financial advice.",
    }


def test_latest_with_odds_returns_success_when_empty(monkeypatch) -> None:
    monkeypatch.setattr(api_main, "load_latest_with_odds", lambda: [])

    response = client.get("/predictions/latest-with-odds")

    assert response.status_code == 200
    assert response.json() == {
        "status": "success",
        "count": 0,
        "predictions": [],
        "note": "Experimental model-vs-market edge. Not financial advice.",
    }
