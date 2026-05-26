from __future__ import annotations

import pytest

from src.evaluation.backtester import (
    american_odds_profit,
    backtest_predictions,
)


def _completed_row(**overrides):
    row = {
        "game_id": "game-1",
        "game_date": "2026-05-01",
        "home_team": "BOS",
        "away_team": "LAL",
        "home_win_probability": 0.65,
        "away_win_probability": 0.35,
        "predicted_winner": "BOS",
        "actual_winner": "BOS",
        "result": "Hit",
        "risk_level": "Low",
        "risk_score": 3,
        "home_odds": -150,
        "away_odds": 130,
        "market_home_probability": 0.55,
        "market_away_probability": 0.45,
        "home_edge": 0.10,
        "away_edge": -0.10,
        "model_edge": 0.10,
        "value_side": "BOS",
        "value_rating": "Large Edge",
    }
    row.update(overrides)
    return row


def _strategy(payload, key):
    return next(row for row in payload["strategies"] if row["strategy"] == key)


def test_american_odds_profit_conversion() -> None:
    assert american_odds_profit(150) == pytest.approx(1.5)
    assert american_odds_profit(-150) == pytest.approx(100 / 150)
    assert american_odds_profit(0) is None
    assert american_odds_profit("bad") is None


def test_flat_betting_roi_uses_one_unit_bets() -> None:
    rows = [
        _completed_row(game_id="win", home_odds=150, actual_winner="BOS"),
        _completed_row(game_id="loss", home_odds=-150, actual_winner="LAL", result="Miss"),
    ]

    payload = backtest_predictions(rows)
    flat = _strategy(payload, "flat_bet_every_model_pick")

    assert flat["total_bets"] == 2
    assert flat["wins"] == 1
    assert flat["losses"] == 1
    assert flat["profit_loss_units"] == pytest.approx(0.5)
    assert flat["roi"] == pytest.approx(0.25)


def test_edge_filtered_strategy_requires_model_pick_edge() -> None:
    rows = [
        _completed_row(game_id="edge", home_edge=0.04, model_edge=0.04),
        _completed_row(game_id="no-edge", home_edge=0.01, model_edge=0.01),
    ]

    payload = backtest_predictions(rows)
    strategy = _strategy(payload, "model_pick_edge_over_3_percent")

    assert strategy["selected_rows"] == 1
    assert strategy["total_bets"] == 1
    assert strategy["average_edge"] == pytest.approx(0.04)


def test_backtest_skips_missing_odds() -> None:
    rows = [_completed_row(home_odds=None, away_odds=None)]

    payload = backtest_predictions(rows)
    flat = _strategy(payload, "flat_bet_every_model_pick")

    assert flat["selected_rows"] == 1
    assert flat["total_bets"] == 0
    assert flat["skipped_missing_odds"] == 1
    assert flat["roi"] is None


def test_medium_or_strong_value_bets_value_side() -> None:
    row = _completed_row(
        predicted_winner="BOS",
        actual_winner="LAL",
        result="Miss",
        value_side="LAL",
        value_rating="Medium Edge",
        away_odds=140,
    )

    payload = backtest_predictions([row])
    strategy = _strategy(payload, "medium_or_strong_value")

    assert strategy["total_bets"] == 1
    assert strategy["wins"] == 1
    assert strategy["profit_loss_units"] == pytest.approx(1.4)

