from __future__ import annotations

import pandas as pd
import pytest

from src.features.odds_features import (
    ODDS_FEATURE_COLUMNS,
    add_odds_features,
    impute_missing_odds_features,
    odds_features_from_snapshot,
)
from src.models.train_model import (
    BASELINE_FEATURE_COLUMNS,
    ODDS_ENHANCED_FEATURE_COLUMNS,
    feature_columns_for_set,
    prepare_feature_dataset,
)


def _baseline_training_frame() -> pd.DataFrame:
    row = {
        "game_id": "game-1",
        "game_date": "2026-04-13",
        "season": "2025-26",
        "home_win": 1,
    }
    row.update({column: 1.0 for column in BASELINE_FEATURE_COLUMNS})
    return pd.DataFrame([row])


def test_odds_feature_extraction_computes_market_fields_from_snapshot() -> None:
    features = odds_features_from_snapshot(
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "NYK",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
            "odds_available": True,
            "home_odds": -150,
            "away_odds": 130,
            "sportsbook_count": 3,
        }
    )

    assert features["odds_available"] == 1.0
    assert features["home_moneyline"] == -150
    assert features["away_moneyline"] == 130
    assert features["home_implied_probability"] == pytest.approx(0.60)
    assert features["away_implied_probability"] == pytest.approx(100 / 230)
    assert features["market_home_probability"] == pytest.approx(
        0.60 / (0.60 + (100 / 230))
    )
    assert features["market_favorite_home"] == 1.0
    assert features["market_confidence"] == pytest.approx(
        features["market_home_probability"]
    )
    assert features["home_market_edge"] == pytest.approx(
        0.60 - features["market_home_probability"]
    )
    assert features["sportsbook_count"] == 3


def test_missing_odds_are_marked_and_can_be_imputed() -> None:
    games = pd.DataFrame(
        [
            {
                "game_id": "game-1",
                "game_date": "2026-04-13",
                "home_team": "BOS",
                "away_team": "NYK",
            }
        ]
    )

    with_odds = add_odds_features(games, odds_predictions=[])

    assert with_odds["odds_available"].iloc[0] == 0
    assert pd.isna(with_odds["home_moneyline"].iloc[0])

    imputed = impute_missing_odds_features(with_odds)

    assert imputed.loc[0, "odds_available"] == 0
    assert imputed.loc[0, "home_moneyline"] == 0
    assert imputed.loc[0, "market_home_probability"] == 0.5
    assert not imputed.loc[:, ODDS_FEATURE_COLUMNS].isna().any().any()


def test_feature_list_generation_keeps_baseline_and_odds_enhanced_separate() -> None:
    baseline = feature_columns_for_set("baseline")
    odds_enhanced = feature_columns_for_set("odds-enhanced")

    assert baseline == BASELINE_FEATURE_COLUMNS
    assert odds_enhanced == ODDS_ENHANCED_FEATURE_COLUMNS
    assert not set(ODDS_FEATURE_COLUMNS).intersection(baseline)
    assert set(ODDS_FEATURE_COLUMNS).issubset(odds_enhanced)


def test_odds_features_ignore_completed_result_fields() -> None:
    base_snapshot = {
        "game_id": "game-1",
        "home_team": "BOS",
        "away_team": "NYK",
        "home_win_probability": 0.60,
        "away_win_probability": 0.40,
        "odds_available": True,
        "home_odds": -150,
        "away_odds": 130,
        "home_edge": 0.02,
        "away_edge": -0.02,
    }
    hit_snapshot = {
        **base_snapshot,
        "home_points": 120,
        "away_points": 100,
        "actual_winner": "BOS",
        "result": "Hit",
    }
    miss_snapshot = {
        **base_snapshot,
        "home_points": 90,
        "away_points": 110,
        "actual_winner": "NYK",
        "result": "Miss",
    }

    assert odds_features_from_snapshot(hit_snapshot) == odds_features_from_snapshot(
        miss_snapshot
    )


def test_training_dataset_can_prepare_odds_features_when_columns_are_missing() -> None:
    prepared = prepare_feature_dataset(
        _baseline_training_frame(),
        feature_columns=ODDS_ENHANCED_FEATURE_COLUMNS,
    )

    assert set(ODDS_FEATURE_COLUMNS).issubset(prepared.columns)
    assert prepared.loc[0, "odds_available"] == 0
    assert prepared.loc[0, "market_home_probability"] == 0.5
    assert not prepared.loc[:, ODDS_ENHANCED_FEATURE_COLUMNS].isna().any().any()
