from __future__ import annotations

import pandas as pd
import pytest

from src.features.build_features import build_feature_dataset
from src.features.build_future_features import build_future_feature_dataset
from src.features.elo_features import (
    DEFAULT_ELO,
    ELO_FEATURE_COLUMNS,
    build_current_elos,
    build_elo_features,
)


def _completed_games() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "game_id": "game-1",
                "game_date": "2026-01-01",
                "home_team": "BOS",
                "away_team": "LAL",
                "home_points": 100,
                "away_points": 90,
                "season": "2025-26",
                "home_win": 1,
            },
            {
                "game_id": "game-2",
                "game_date": "2026-01-01",
                "home_team": "NYK",
                "away_team": "MIA",
                "home_points": 90,
                "away_points": 95,
                "season": "2025-26",
                "home_win": 0,
            },
            {
                "game_id": "game-3",
                "game_date": "2026-01-02",
                "home_team": "BOS",
                "away_team": "NYK",
                "home_points": 80,
                "away_points": 90,
                "season": "2025-26",
                "home_win": 0,
            },
            {
                "game_id": "game-4",
                "game_date": "2026-01-02",
                "home_team": "LAL",
                "away_team": "MIA",
                "home_points": 91,
                "away_points": 88,
                "season": "2025-26",
                "home_win": 1,
            },
        ]
    )


def test_first_games_use_default_elo_for_all_teams_on_same_date() -> None:
    elo_features = build_elo_features(_completed_games())

    assert elo_features.loc["game-1", "home_elo"] == DEFAULT_ELO
    assert elo_features.loc["game-1", "away_elo"] == DEFAULT_ELO
    assert elo_features.loc["game-2", "home_elo"] == DEFAULT_ELO
    assert elo_features.loc["game-2", "away_elo"] == DEFAULT_ELO


def test_winners_gain_elo_and_losers_lose_elo_after_completed_game() -> None:
    ratings = build_current_elos(
        _completed_games().iloc[:1],
        as_of_date=pd.Timestamp("2026-01-02"),
    )

    assert ratings["BOS"] > DEFAULT_ELO
    assert ratings["LAL"] < DEFAULT_ELO
    assert ratings["BOS"] == pytest.approx(1510.0)
    assert ratings["LAL"] == pytest.approx(1490.0)


def test_current_game_result_does_not_leak_into_its_own_elo_features() -> None:
    home_win = _completed_games().iloc[:1].copy()
    home_loss = home_win.copy()
    home_loss.loc[:, "home_points"] = 90
    home_loss.loc[:, "away_points"] = 100
    home_loss.loc[:, "home_win"] = 0

    home_win_elo = build_elo_features(home_win).loc["game-1"]
    home_loss_elo = build_elo_features(home_loss).loc["game-1"]

    assert home_win_elo["home_elo"] == home_loss_elo["home_elo"] == DEFAULT_ELO
    assert home_win_elo["away_elo"] == home_loss_elo["away_elo"] == DEFAULT_ELO
    assert home_win_elo["elo_diff"] == home_loss_elo["elo_diff"] == 0.0


def test_next_day_games_use_prior_completed_results_only() -> None:
    elo_features = build_elo_features(_completed_games())

    assert elo_features.loc["game-3", "home_elo"] == pytest.approx(1510.0)
    assert elo_features.loc["game-3", "away_elo"] == pytest.approx(1490.0)
    assert elo_features.loc["game-3", "elo_diff"] == pytest.approx(20.0)


def test_feature_dataset_includes_elo_columns() -> None:
    features = build_feature_dataset(_completed_games())

    for column in ELO_FEATURE_COLUMNS:
        assert column in features.columns

    game_3 = features.set_index("game_id").loc["game-3"]
    assert game_3["home_elo"] == pytest.approx(1510.0)
    assert game_3["away_elo"] == pytest.approx(1490.0)
    assert game_3["elo_diff"] == pytest.approx(20.0)


def test_future_feature_dataset_includes_elo_columns_without_retrained_artifact() -> None:
    upcoming_games = pd.DataFrame(
        [
            {
                "game_id": "future-1",
                "game_date": "2026-01-02",
                "home_team": "BOS",
                "away_team": "NYK",
                "season": "2025-26",
                "status": "Scheduled",
            }
        ]
    )

    future_features = build_future_feature_dataset(
        completed_games=_completed_games().iloc[:2],
        upcoming_games=upcoming_games,
        feature_columns=[],
    )

    for column in ELO_FEATURE_COLUMNS:
        assert column in future_features.columns

    future_game = future_features.set_index("game_id").loc["future-1"]
    assert future_game["home_elo"] == pytest.approx(1510.0)
    assert future_game["away_elo"] == pytest.approx(1490.0)
    assert future_game["elo_diff"] == pytest.approx(20.0)
