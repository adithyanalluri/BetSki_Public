from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pandas as pd

from src.data.fetch_schedule import structure_upcoming_games
from src.predictions.generate_predictions import (
    build_live_future_features,
    generate_latest_prediction_groups,
)
from src.services.future_prediction_service import RESPONSE_KEYS


MODEL_COLUMNS = [
    "home_last_5_win_pct",
    "home_last_10_point_diff",
    "home_avg_points_scored",
    "home_avg_points_allowed",
    "away_last_5_win_pct",
    "away_last_10_point_diff",
    "away_avg_points_scored",
    "away_avg_points_allowed",
    "home_rest_days",
    "away_rest_days",
    "home_back_to_back",
    "away_back_to_back",
    "home_elo",
    "away_elo",
    "elo_diff",
]


def _future_features(game_date: str = "2026-05-18") -> pd.DataFrame:
    rows = [
        {
            "game_id": "future-1",
            "game_date": game_date,
            "home_team": "BOS",
            "away_team": "LAL",
            "season": "2025-26",
            "status": "7:30 pm ET",
            "home_last_5_win_pct": 0.8,
            "home_last_10_point_diff": 7.5,
            "home_avg_points_scored": 116.0,
            "home_avg_points_allowed": 108.0,
            "away_last_5_win_pct": 0.4,
            "away_last_10_point_diff": -2.0,
            "away_avg_points_scored": 109.0,
            "away_avg_points_allowed": 112.0,
            "home_rest_days": 2,
            "away_rest_days": 1,
            "home_back_to_back": 0,
            "away_back_to_back": 1,
            "home_elo": 1530.0,
            "away_elo": 1485.0,
            "elo_diff": 45.0,
        }
    ]
    return pd.DataFrame(rows, columns=[
        "game_id",
        "game_date",
        "home_team",
        "away_team",
        "season",
        "status",
        *MODEL_COLUMNS,
    ])


def _schedule_row(
    game_id: str,
    game_date: str = "05/20/2026 00:00:00",
    game_datetime: str = "2026-05-20T20:30:00Z",
    status_id: int = 1,
    status_text: str = "8:30 pm ET",
    if_necessary: str = "false",
    postponed_status: str = "N",
    home_team: str | None = "BOS",
    away_team: str | None = "LAL",
) -> dict[str, object]:
    return {
        "gameId": game_id,
        "gameDate": game_date,
        "gameDateTimeEst": game_datetime,
        "gameStatus": status_id,
        "gameStatusText": status_text,
        "ifNecessary": if_necessary,
        "postponedStatus": postponed_status,
        "homeTeam_teamId": None,
        "homeTeam_teamTricode": home_team,
        "awayTeam_teamId": None,
        "awayTeam_teamTricode": away_team,
    }


def test_structure_upcoming_games_keeps_confirmed_scheduled_games() -> None:
    schedule = pd.DataFrame([_schedule_row("confirmed-1")])

    upcoming = structure_upcoming_games(
        schedule=schedule,
        start_date=date(2026, 5, 19),
        end_date=date(2026, 5, 21),
        season="2025-26",
    )

    assert upcoming["game_id"].tolist() == ["confirmed-1"]
    assert upcoming.loc[0, "game_date"] == "2026-05-20"
    assert upcoming.loc[0, "home_team"] == "BOS"
    assert upcoming.loc[0, "away_team"] == "LAL"
    assert upcoming.loc[0, "status"] == "8:30 pm ET"


def test_structure_upcoming_games_excludes_if_necessary_placeholders() -> None:
    schedule = pd.DataFrame(
        [
            _schedule_row("confirmed-1"),
            _schedule_row("placeholder-5", if_necessary="true"),
        ]
    )

    upcoming = structure_upcoming_games(
        schedule=schedule,
        start_date=date(2026, 5, 19),
        end_date=date(2026, 5, 21),
        season="2025-26",
    )

    assert upcoming["game_id"].tolist() == ["confirmed-1"]


def test_structure_upcoming_games_excludes_final_games() -> None:
    schedule = pd.DataFrame(
        [
            _schedule_row("confirmed-1"),
            _schedule_row("final-1", status_id=3, status_text="Final"),
        ]
    )

    upcoming = structure_upcoming_games(
        schedule=schedule,
        start_date=date(2026, 5, 19),
        end_date=date(2026, 5, 21),
        season="2025-26",
    )

    assert upcoming["game_id"].tolist() == ["confirmed-1"]


def test_structure_upcoming_games_excludes_missing_or_invalid_dates() -> None:
    schedule = pd.DataFrame(
        [
            _schedule_row("confirmed-1"),
            _schedule_row("invalid-game-date", game_date="not-a-date"),
            _schedule_row("missing-game-datetime", game_datetime=""),
        ]
    )

    upcoming = structure_upcoming_games(
        schedule=schedule,
        start_date=date(2026, 5, 19),
        end_date=date(2026, 5, 21),
        season="2025-26",
    )

    assert upcoming["game_id"].tolist() == ["confirmed-1"]


def test_structure_upcoming_games_excludes_tentative_or_postponed_games() -> None:
    schedule = pd.DataFrame(
        [
            _schedule_row("confirmed-1"),
            _schedule_row("tentative-1", status_text="TBD"),
            _schedule_row("postponed-1", status_text="Postponed", postponed_status="P"),
            _schedule_row("canceled-1", status_text="Canceled"),
        ]
    )

    upcoming = structure_upcoming_games(
        schedule=schedule,
        start_date=date(2026, 5, 19),
        end_date=date(2026, 5, 21),
        season="2025-26",
    )

    assert upcoming["game_id"].tolist() == ["confirmed-1"]


class FakeFuturePredictionService:
    def __init__(self, future_features: pd.DataFrame | None = None, **_: object) -> None:
        self.future_features = (
            future_features.copy()
            if future_features is not None
            else _future_features("2026-05-18")
        )
        self.future_features_path = "fake_future_features.csv"

    def predict_by_game_id(self, game_id: str) -> dict[str, object]:
        game = self.future_features[self.future_features["game_id"].astype(str) == str(game_id)]
        if game.empty:
            raise ValueError(f"Missing fake game_id: {game_id}")
        row = game.iloc[0]
        return {
            "game_id": str(row["game_id"]),
            "game_date": str(pd.to_datetime(row["game_date"]).date()),
            "home_team": str(row["home_team"]),
            "away_team": str(row["away_team"]),
            "home_win_probability": 0.61,
            "away_win_probability": 0.39,
            "predicted_winner": str(row["home_team"]),
            "risk_score": 4,
            "risk_level": "Moderate",
            "reasons": [],
        }


def test_build_live_future_features_uses_live_schedule_and_model_columns() -> None:
    completed_games = pd.DataFrame({"game_id": ["completed-1"]})
    upcoming_games = pd.DataFrame({"game_id": ["future-1"]})
    future_features = _future_features()

    with (
        patch(
            "src.predictions.generate_predictions.fetch_upcoming_games",
            return_value=upcoming_games,
        ) as fetch_upcoming,
        patch(
            "src.predictions.generate_predictions.load_all_games",
            return_value=completed_games,
        ) as load_completed,
        patch(
            "src.predictions.generate_predictions.load_feature_columns",
            return_value=MODEL_COLUMNS,
        ),
        patch(
            "src.predictions.generate_predictions.build_future_feature_dataset",
            return_value=future_features,
        ) as build_features,
        patch("src.predictions.generate_predictions._save_future_features") as save_features,
    ):
        result = build_live_future_features(
            cutoff_date=date(2026, 5, 18),
            lookahead_days=3,
        )

    fetch_upcoming.assert_called_once_with(
        start_date=date(2026, 5, 18),
        days=3,
    )
    load_completed.assert_called_once()
    build_features.assert_called_once()
    _, build_kwargs = build_features.call_args
    assert build_kwargs["completed_games"].equals(completed_games)
    assert build_kwargs["upcoming_games"].equals(upcoming_games)
    assert build_kwargs["feature_columns"] == MODEL_COLUMNS
    save_features.assert_called_once()
    assert result.equals(future_features)
    assert [column for column in result.columns if column in MODEL_COLUMNS] == MODEL_COLUMNS
    assert {"home_elo", "away_elo", "elo_diff"}.issubset(result.columns)


def test_generate_latest_prediction_groups_uses_live_future_features() -> None:
    future_features = _future_features()

    with (
        patch(
            "src.predictions.generate_predictions.build_live_future_features",
            return_value=future_features,
        ),
        patch(
            "src.predictions.generate_predictions.FuturePredictionService",
            FakeFuturePredictionService,
        ),
    ):
        groups = generate_latest_prediction_groups(
            cutoff_date=date(2026, 5, 18),
            lookahead_days=3,
        )

    assert groups["metadata"]["future_features_mode"] == "live"
    assert groups["metadata"]["future_features_rows"] == 1
    assert groups["metadata"]["future_features_error"] is None
    assert len(groups["latest_predictions"]) == 1
    assert set(groups["latest_predictions"][0]) == set(RESPONSE_KEYS)


def test_generate_latest_prediction_groups_falls_back_to_static_features() -> None:
    with (
        patch(
            "src.predictions.generate_predictions.build_live_future_features",
            side_effect=RuntimeError("schedule unavailable"),
        ),
        patch(
            "src.predictions.generate_predictions.FuturePredictionService",
            FakeFuturePredictionService,
        ),
    ):
        groups = generate_latest_prediction_groups(
            cutoff_date=date(2026, 5, 18),
            lookahead_days=3,
        )

    assert groups["metadata"]["future_features_mode"] == "static_fallback"
    assert groups["metadata"]["future_features_error"] == "schedule unavailable"
    assert groups["metadata"]["future_features_rows"] == 1
    assert len(groups["latest_predictions"]) == 1
    assert set(groups["latest_predictions"][0]) == set(RESPONSE_KEYS)
