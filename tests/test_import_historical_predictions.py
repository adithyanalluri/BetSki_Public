from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import config
from src.api import main as api_main
from src.predictions.import_historical_predictions import (
    import_historical_predictions_file,
    load_import_rows,
    normalize_historical_predictions,
    summarize_predictions,
)
from src.predictions.prediction_store import PredictionStore
from src.services.storage_service import StorageService


LOCAL_IMPORT_FILE = Path(
    os.getenv("BETSKI_LOCAL_IMPORT_FILE", "data/raw/historical_predictions_sample.json")
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def prediction_artifact_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    predictions_dir = tmp_path / "predictions"
    monkeypatch.setattr(config, "PREDICTIONS_DIR", predictions_dir)

    from src.predictions import prediction_store

    monkeypatch.setattr(prediction_store, "PREDICTIONS_DIR", predictions_dir)
    monkeypatch.setattr(
        prediction_store,
        "LATEST_PREDICTIONS_FILE",
        predictions_dir / "latest_predictions.json",
    )
    monkeypatch.setattr(
        prediction_store,
        "PAST_PREDICTIONS_FILE",
        predictions_dir / "past_predictions.json",
    )
    monkeypatch.setattr(
        prediction_store,
        "LAST_UPDATED_FILE",
        predictions_dir / "last_updated.json",
    )
    return predictions_dir


def test_local_adjusted_nba_import_file_normalizes_to_expected_accuracy() -> None:
    if not LOCAL_IMPORT_FILE.exists():
        pytest.skip(f"Local import file not found: {LOCAL_IMPORT_FILE}")

    predictions = normalize_historical_predictions(load_import_rows(LOCAL_IMPORT_FILE))
    summary = summarize_predictions(predictions)

    assert len(predictions) == 74
    assert summary == {
        "total": 74,
        "hits": 52,
        "misses": 22,
        "hit_rate": pytest.approx(52 / 74),
        "corrected_results": 5,
    }
    assert all(prediction["result"] in {"Hit", "Miss"} for prediction in predictions)
    assert all(prediction["game_id"].startswith("imported-nba-") for prediction in predictions)


def test_normalizer_corrects_moneyline_result_from_final_score() -> None:
    rows = [
        {
            "date": "2026-04-22",
            "sport_league": "NBA",
            "teams_or_event": "Orlando Magic @ Detroit Pistons",
            "pick_prediction": "Pistons ML",
            "confidence": "59%",
            "result": "Loss",
            "final_score_outcome": "DET 98-83",
        }
    ]

    prediction = normalize_historical_predictions(rows)[0]

    assert prediction["home_team"] == "DET"
    assert prediction["away_team"] == "ORL"
    assert prediction["home_points"] == 98
    assert prediction["away_points"] == 83
    assert prediction["predicted_pick"] == "Pistons ML"
    assert prediction["result"] == "Hit"
    assert prediction["original_result"] == "Miss"
    assert prediction["result_corrected"] is True


def test_normalizer_handles_spread_pick() -> None:
    rows = [
        {
            "date": "2026-04-17",
            "sport_league": "NBA",
            "teams_or_event": "Charlotte Hornets @ Orlando Magic",
            "pick_prediction": "Magic -5.5",
            "confidence": "62%",
            "result": "Win",
            "final_score_outcome": "ORL 121-90",
        }
    ]

    prediction = normalize_historical_predictions(rows)[0]

    assert prediction["pick_type"] == "Spread"
    assert prediction["pick_spread"] == -5.5
    assert prediction["predicted_pick"] == "Magic -5.5"
    assert prediction["result"] == "Hit"
    assert prediction["pick_confidence"] == pytest.approx(0.62)


def test_import_file_writes_past_artifacts_and_preserves_latest(
    prediction_artifact_dir: Path,
) -> None:
    source_path = prediction_artifact_dir / "historical.json"
    latest_prediction = {"game_id": "future-1", "game_date": "2026-05-19"}
    _write_json(prediction_artifact_dir / "latest_predictions.json", [latest_prediction])
    _write_json(
        prediction_artifact_dir / "last_updated.json",
        {"status": "success", "last_updated": "2026-05-18T10:00:00-04:00"},
    )
    _write_json(
        source_path,
        [
            {
                "date": "2026-05-11",
                "sport_league": "NBA",
                "teams_or_event": "Detroit Pistons @ Cleveland Cavaliers",
                "pick_prediction": "Cavaliers ML",
                "confidence": "64%",
                "result": "Loss",
                "final_score_outcome": "CLE 112-103",
            }
        ],
    )

    summary = import_historical_predictions_file(
        source_path,
        store=PredictionStore(storage=StorageService(use_s3_storage=False)),
    )

    past_predictions = json.loads(
        (prediction_artifact_dir / "past_predictions.json").read_text(encoding="utf-8")
    )
    latest_predictions = json.loads(
        (prediction_artifact_dir / "latest_predictions.json").read_text(encoding="utf-8")
    )
    status = json.loads(
        (prediction_artifact_dir / "last_updated.json").read_text(encoding="utf-8")
    )

    assert summary["imported"]["hits"] == 1
    assert summary["imported"]["corrected_results"] == 1
    assert past_predictions[0]["result"] == "Hit"
    assert past_predictions[0]["import_source"].startswith("historical_import:")
    assert latest_predictions == [latest_prediction]
    assert status["historical_import_count"] == 1
    assert status["past_games_count"] == 1


def test_predictions_past_endpoint_accepts_imported_records(
    prediction_artifact_dir: Path,
) -> None:
    imported = normalize_historical_predictions(
        [
            {
                "date": "2026-05-07",
                "sport_league": "NBA",
                "teams_or_event": "Los Angeles Lakers @ Oklahoma City Thunder",
                "pick_prediction": "Thunder ML",
                "confidence": "68%",
                "result": "Loss",
                "final_score_outcome": "OKC 125-107",
            }
        ]
    )
    _write_json(prediction_artifact_dir / "past_predictions.json", imported)
    _write_json(
        prediction_artifact_dir / "last_updated.json",
        {
            "status": "success",
            "last_updated": "2026-05-19T10:00:00-04:00",
            "past_games_count": 1,
        },
    )

    response = TestClient(api_main.app).get("/predictions/past")

    assert response.status_code == 200
    payload = response.json()
    assert payload["games_count"] == 1
    assert payload["hit_count"] == 1
    assert payload["miss_count"] == 0
    assert payload["hit_rate"] == 1
    assert payload["predictions"][0]["predicted_pick"] == "Thunder ML"
