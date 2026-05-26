from __future__ import annotations

import pytest

from src.odds.compare_model_to_market import (
    compare_predictions_to_odds,
    enrich_predictions_with_odds,
    matching_odds_for_prediction,
    select_best_market_rows,
)


def test_matching_prediction_and_odds_produces_comparison_row() -> None:
    predictions = [
        {
            "game_id": "game-1",
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
            "predicted_winner": "BOS",
        }
    ]
    normalized_odds = [
        {
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": 110,
        }
    ]

    rows = compare_predictions_to_odds(predictions, normalized_odds)

    assert len(rows) == 1
    assert rows[0]["game_id"] == "game-1"
    assert rows[0]["sportsbook"] == "DraftKings"
    assert rows[0]["home_implied_probability"] == pytest.approx(110 / 210)
    assert rows[0]["away_implied_probability"] == pytest.approx(100 / 210)
    assert rows[0]["market_home_probability"] == pytest.approx(
        (110 / 210) / ((110 / 210) + (100 / 210))
    )
    assert rows[0]["market_away_probability"] == pytest.approx(
        (100 / 210) / ((110 / 210) + (100 / 210))
    )
    assert rows[0]["market_adjusted_home_probability"] == pytest.approx(
        0.7 * 0.60 + 0.3 * rows[0]["market_home_probability"]
    )
    assert rows[0]["market_adjusted_away_probability"] == pytest.approx(
        0.7 * 0.40 + 0.3 * rows[0]["market_away_probability"]
    )
    assert rows[0]["model_market_agreement"] is True


def test_one_prediction_with_two_sportsbook_rows_produces_two_output_rows() -> None:
    predictions = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.55,
            "away_win_probability": 0.45,
        }
    ]
    normalized_odds = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": 110,
        },
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "home_odds": -120,
            "away_odds": 100,
        },
    ]

    rows = compare_predictions_to_odds(predictions, normalized_odds)

    assert [row["sportsbook"] for row in rows] == ["DraftKings", "FanDuel"]


def test_select_best_market_rows_returns_one_row_for_two_sportsbooks() -> None:
    rows = [
        {
            "game_id": "game-1",
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "DraftKings",
            "model_edge": 0.04,
            "value_side": "BOS",
        },
        {
            "game_id": "game-1",
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "FanDuel",
            "model_edge": 0.03,
            "value_side": "BOS",
        },
    ]

    selected = select_best_market_rows(rows)

    assert len(selected) == 1
    assert selected[0]["sportsbook"] == "DraftKings"


def test_select_best_market_rows_highest_model_edge_wins() -> None:
    rows = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "DraftKings",
            "model_edge": 0.02,
            "value_side": "BOS",
        },
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "FanDuel",
            "model_edge": 0.08,
            "value_side": "LAL",
        },
    ]

    selected = select_best_market_rows(rows)

    assert selected[0]["sportsbook"] == "FanDuel"


def test_select_best_market_rows_tie_prefers_value_side_matching_winner() -> None:
    rows = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "DraftKings",
            "model_edge": 0.06,
            "value_side": "LAL",
        },
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "FanDuel",
            "model_edge": 0.06,
            "value_side": "BOS",
        },
    ]

    selected = select_best_market_rows(rows)

    assert selected[0]["sportsbook"] == "FanDuel"


def test_select_best_market_rows_missing_game_id_groups_by_matchup() -> None:
    rows = [
        {
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "DraftKings",
            "model_edge": 0.01,
            "value_side": "BOS",
        },
        {
            "game_date": "2026-05-17",
            "home_team": "BOS",
            "away_team": "LAL",
            "predicted_winner": "BOS",
            "sportsbook": "FanDuel",
            "model_edge": 0.02,
            "value_side": "BOS",
        },
    ]

    selected = select_best_market_rows(rows)

    assert len(selected) == 1
    assert selected[0]["sportsbook"] == "FanDuel"


def test_select_best_market_rows_adds_sportsbook_summary_fields() -> None:
    rows = [
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "model_edge": 0.04,
        },
        {
            "game_id": "game-1",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "model_edge": 0.03,
        },
    ]

    selected = select_best_market_rows(rows)

    assert selected[0]["sportsbook_count"] == 2
    assert selected[0]["available_sportsbooks"] == ["DraftKings", "FanDuel"]


def test_matching_odds_for_prediction_uses_team_and_date() -> None:
    prediction = {
        "game_date": "2026-05-17",
        "home_team": "Boston Celtics",
        "away_team": "Los Angeles Lakers",
    }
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
            "game_date": "2026-05-18",
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "FanDuel",
            "home_odds": -115,
            "away_odds": 105,
        },
    ]

    matches = matching_odds_for_prediction(prediction, normalized_odds)

    assert len(matches) == 1
    assert matches[0]["sportsbook"] == "DraftKings"


def test_select_best_market_rows_invalid_input_raises_type_error() -> None:
    with pytest.raises(TypeError):
        select_best_market_rows({"game_id": "not-a-list"})  # type: ignore[arg-type]


def test_positive_home_edge_sets_value_side_to_home_team() -> None:
    predictions = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.65,
            "away_win_probability": 0.35,
        }
    ]
    normalized_odds = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": 110,
        }
    ]

    row = compare_predictions_to_odds(predictions, normalized_odds)[0]

    assert row["value_side"] == "BOS"
    assert row["model_edge"] == pytest.approx(row["home_edge"])
    assert row["value_rating"] == "Large Edge"


def test_positive_away_edge_sets_value_side_to_away_team() -> None:
    predictions = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.45,
            "away_win_probability": 0.55,
        }
    ]
    normalized_odds = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": 110,
        }
    ]

    row = compare_predictions_to_odds(predictions, normalized_odds)[0]

    assert row["value_side"] == "LAL"
    assert row["model_edge"] == pytest.approx(row["away_edge"])
    assert row["value_rating"] == "Medium Edge"


def test_no_positive_edge_returns_no_value_side_and_no_edge_rating() -> None:
    predictions = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.50,
            "away_win_probability": 0.50,
        }
    ]
    normalized_odds = [
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "DraftKings",
            "home_odds": -110,
            "away_odds": -110,
        }
    ]

    row = compare_predictions_to_odds(predictions, normalized_odds)[0]

    assert row["value_side"] is None
    assert row["model_edge"] == 0
    assert row["value_rating"] == "No Edge"


@pytest.mark.parametrize(
    ("predictions", "normalized_odds"),
    [
        ({}, []),
        ([], {}),
    ],
)
def test_invalid_input_type_raises_type_error(
    predictions: object,
    normalized_odds: object,
) -> None:
    with pytest.raises(TypeError):
        compare_predictions_to_odds(predictions, normalized_odds)  # type: ignore[arg-type]


def test_malformed_rows_are_skipped_safely() -> None:
    predictions = [
        None,
        {"home_team": "BOS", "away_team": "LAL"},
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "home_win_probability": 0.60,
            "away_win_probability": 0.40,
        },
    ]
    normalized_odds = [
        None,
        {"home_team": "BOS", "away_team": "LAL", "home_odds": -110},
        {
            "home_team": "BOS",
            "away_team": "LAL",
            "sportsbook": "BadBook",
            "home_odds": 0,
            "away_odds": 110,
        },
    ]

    assert compare_predictions_to_odds(predictions, normalized_odds) == []


def test_enrich_predictions_with_odds_preserves_prediction_when_no_odds() -> None:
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

    rows = enrich_predictions_with_odds(predictions, [])

    assert rows[0]["game_id"] == "game-1"
    assert rows[0]["market_home_probability"] is None
    assert rows[0]["market_adjusted_home_probability"] is None
    assert rows[0]["odds_available"] is False
