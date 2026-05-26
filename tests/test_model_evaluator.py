from __future__ import annotations

import pytest

from src.evaluation.model_evaluator import evaluate_predictions


def _completed_row(**overrides):
    row = {
        "game_id": "game-1",
        "game_date": "2026-05-01",
        "home_team": "BOS",
        "away_team": "LAL",
        "home_win_probability": 0.70,
        "away_win_probability": 0.30,
        "predicted_winner": "BOS",
        "actual_winner": "BOS",
        "result": "Hit",
        "risk_level": "Low",
        "risk_score": 3,
    }
    row.update(overrides)
    return row


def test_evaluate_predictions_calculates_model_accuracy() -> None:
    rows = [
        _completed_row(game_id="hit", actual_winner="BOS", result="Hit"),
        _completed_row(game_id="miss", actual_winner="LAL", result="Miss"),
    ]

    payload = evaluate_predictions(rows)

    assert payload["total_completed_predictions"] == 2
    assert payload["core_metrics"]["model_accuracy"] == pytest.approx(0.5)
    assert payload["core_metrics"]["brier_score"] == pytest.approx(
        (((0.70 - 1) ** 2) + ((0.70 - 0) ** 2)) / 2
    )
    assert payload["risk_level_metrics"][0]["risk_level"] == "Low"
    assert payload["risk_level_metrics"][0]["accuracy"] == pytest.approx(0.5)


def test_evaluate_predictions_handles_missing_odds_without_crashing() -> None:
    payload = evaluate_predictions([_completed_row()])

    assert payload["market_coverage"] == {
        "rows_with_market_probabilities": 0,
        "rows_missing_market_probabilities": 1,
    }
    assert payload["core_metrics"]["sportsbook_favorite_accuracy"] is None
    assert payload["market_comparison"] == []


def test_evaluate_predictions_skips_pending_and_malformed_rows() -> None:
    rows = [
        _completed_row(),
        _completed_row(game_id="pending", result="Pending final"),
        {"result": "Hit"},
        None,
    ]

    payload = evaluate_predictions(rows)  # type: ignore[list-item]

    assert payload["total_rows_loaded"] == 4
    assert payload["total_completed_predictions"] == 1
    assert payload["skipped_rows"]["incomplete_results"] == 1
    assert payload["skipped_rows"]["missing_required_fields"] == 1
    assert payload["skipped_rows"]["non_object_rows"] == 1


def test_evaluate_predictions_reports_market_comparison_when_odds_exist() -> None:
    row = _completed_row(
        market_home_probability=0.60,
        market_away_probability=0.40,
        model_edge=0.10,
        value_side="BOS",
        value_rating="Large Edge",
    )

    payload = evaluate_predictions([row])

    assert payload["market_coverage"]["rows_with_market_probabilities"] == 1
    assert payload["core_metrics"]["sportsbook_favorite_accuracy"] == 1
    assert payload["core_metrics"]["model_vs_sportsbook_agreement_rate"] == 1
    assert payload["market_comparison"][0]["sportsbook_favorite"] == "BOS"
    assert payload["market_comparison"][0]["edge_percentage"] == pytest.approx(10.0)


def test_evaluate_predictions_builds_confidence_buckets() -> None:
    rows = [
        _completed_row(home_win_probability=0.53, away_win_probability=0.47),
        _completed_row(
            game_id="game-2",
            home_win_probability=0.82,
            away_win_probability=0.18,
        ),
    ]

    payload = evaluate_predictions(rows)
    buckets = {
        bucket["bucket"]: bucket
        for bucket in payload["confidence_bucket_metrics"]
    }

    assert buckets["50-55%"]["count"] == 1
    assert buckets["80%+"]["count"] == 1

