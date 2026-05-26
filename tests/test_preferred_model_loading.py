from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.models.predict import load_preferred_model
from src.models.train_model import FEATURE_COLUMNS
from src.services.prediction_service import PredictionService


class FakeProbabilityModel:
    classes_ = np.array([0, 1])

    def __init__(self, home_probability: float) -> None:
        self.home_probability = home_probability

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        probabilities = np.array(
            [1 - self.home_probability, self.home_probability],
            dtype=float,
        )
        return np.tile(probabilities, (len(rows), 1))


def test_preferred_model_uses_calibrated_artifact_when_present(tmp_path: Path) -> None:
    raw_model_path = tmp_path / "model.pkl"
    calibrated_model_path = tmp_path / "calibrated_model.pkl"
    joblib.dump(FakeProbabilityModel(0.40), raw_model_path)
    joblib.dump(FakeProbabilityModel(0.70), calibrated_model_path)

    loaded_model = load_preferred_model(
        model_path=raw_model_path,
        calibrated_model_path=calibrated_model_path,
    )

    assert loaded_model.artifact_name == "calibrated_model"
    assert loaded_model.path == calibrated_model_path
    assert loaded_model.model.home_probability == 0.70


def test_preferred_model_falls_back_to_raw_artifact_when_calibrated_missing(
    tmp_path: Path,
) -> None:
    raw_model_path = tmp_path / "model.pkl"
    calibrated_model_path = tmp_path / "calibrated_model.pkl"
    joblib.dump(FakeProbabilityModel(0.40), raw_model_path)

    loaded_model = load_preferred_model(
        model_path=raw_model_path,
        calibrated_model_path=calibrated_model_path,
    )

    assert loaded_model.artifact_name == "raw_model"
    assert loaded_model.path == raw_model_path
    assert loaded_model.model.home_probability == 0.40


def test_prediction_response_fields_are_unchanged_with_preferred_model(
    tmp_path: Path,
) -> None:
    raw_model_path = tmp_path / "model.pkl"
    calibrated_model_path = tmp_path / "calibrated_model.pkl"
    feature_columns_path = tmp_path / "feature_columns.json"
    features_path = tmp_path / "features.csv"

    joblib.dump(FakeProbabilityModel(0.40), raw_model_path)
    joblib.dump(FakeProbabilityModel(0.70), calibrated_model_path)
    feature_columns_path.write_text(json.dumps(FEATURE_COLUMNS), encoding="utf-8")
    _feature_rows().to_csv(features_path, index=False)

    service = PredictionService(
        model_path=raw_model_path,
        calibrated_model_path=calibrated_model_path,
        feature_columns_path=feature_columns_path,
        features_path=features_path,
    )
    response = service.predict_by_game_id("game-1")

    assert service.model_artifact_name == "calibrated_model"
    assert set(response) == {
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "home_win_probability",
        "away_win_probability",
        "predicted_winner",
        "risk_score",
        "risk_level",
        "reasons",
    }
    assert response["home_win_probability"] == 0.70
    assert response["away_win_probability"] == pytest.approx(0.30)
    assert response["predicted_winner"] == "BOS"


def _feature_rows() -> pd.DataFrame:
    row = {
        "game_id": "game-1",
        "game_date": "2026-01-01",
        "home_team": "BOS",
        "away_team": "LAL",
        "home_points": 100,
        "away_points": 90,
        "season": "2025-26",
        "home_win": 1,
        "home_last_5_win_pct": 0.8,
        "home_last_10_point_diff": 8.0,
        "home_avg_points_scored": 115.0,
        "home_avg_points_allowed": 107.0,
        "away_last_5_win_pct": 0.4,
        "away_last_10_point_diff": -2.0,
        "away_avg_points_scored": 108.0,
        "away_avg_points_allowed": 112.0,
        "home_rest_days": 2,
        "away_rest_days": 1,
        "home_back_to_back": 0,
        "away_back_to_back": 1,
        "home_elo": 1510.0,
        "away_elo": 1490.0,
        "elo_diff": 20.0,
    }
    return pd.DataFrame([row])
