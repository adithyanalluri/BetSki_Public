from __future__ import annotations

from datetime import date
import unittest
from unittest.mock import patch

import pandas as pd

from src.predictions.generate_predictions import (
    _merge_past_prediction_records,
    _sort_predictions_newest_first,
    generate_espn_past_prediction_fallback,
)


class FakePredictionService:
    def __init__(self) -> None:
        self.features = pd.DataFrame(
            {
                "game_date": ["2026-04-12"],
            }
        )


class FakePredictionStore:
    def load_latest_with_odds(self) -> tuple[list[dict], str]:
        return ([], "LOCAL")

    def load_latest(self) -> tuple[list[dict], str]:
        return (
            [
                {
                    "game_id": "nba-game-1",
                    "game_date": "2026-04-13",
                    "home_team": "NYK",
                    "away_team": "BOS",
                    "predicted_winner": "NYK",
                    "home_win_probability": 0.55,
                    "away_win_probability": 0.45,
                    "risk_score": 5,
                    "risk_level": "Moderate",
                    "reasons": [],
                }
            ],
            "LOCAL",
        )

    def load_past(self) -> tuple[list[dict], str]:
        return ([], "LOCAL")


class EspnPastPredictionFallbackTests(unittest.TestCase):
    def test_fetches_stale_completed_window_and_evaluates_matching_prediction(
        self,
    ) -> None:
        espn_scores = pd.DataFrame(
            [
                {
                    "game_id": "espn-game-1",
                    "game_date": "2026-04-13",
                    "home_team": "NY",
                    "away_team": "BOS",
                    "home_points": 101,
                    "away_points": 99,
                    "status": "Final",
                    "actual_winner": "NY",
                }
            ]
        )

        with patch(
            "src.predictions.generate_predictions.fetch_espn_nba_scores_range",
            return_value=espn_scores,
        ) as fetch_scores:
            predictions = generate_espn_past_prediction_fallback(
                service=FakePredictionService(),
                store=FakePredictionStore(),
                cutoff_date=date(2026, 5, 17),
                candidates=[],
            )

        fetch_scores.assert_called_once_with("2026-04-13", "2026-05-17")
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0]["game_id"], "nba-game-1")
        self.assertEqual(predictions[0]["home_points"], 101)
        self.assertEqual(predictions[0]["away_points"], 99)
        self.assertEqual(predictions[0]["actual_winner"], "NYK")
        self.assertEqual(predictions[0]["result"], "Hit")
        self.assertEqual(predictions[0]["result_source"], "ESPN scoreboard")

    def test_past_predictions_sort_newest_first(self) -> None:
        predictions = _sort_predictions_newest_first(
            [
                {"game_id": "old", "game_date": "2026-04-12"},
                {"game_id": "new", "game_date": "2026-05-16"},
                {"game_id": "middle", "game_date": "2026-04-30"},
            ]
        )

        self.assertEqual(
            [prediction["game_id"] for prediction in predictions],
            ["new", "middle", "old"],
        )

    def test_completed_latest_with_odds_snapshot_preserves_market_fields(self) -> None:
        class StoreWithOddsSnapshot:
            def load_latest_with_odds(self):
                return (
                    [
                        {
                            "game_id": "nba-game-1",
                            "game_date": "2026-04-13",
                            "home_team": "NYK",
                            "away_team": "BOS",
                            "predicted_winner": "NYK",
                            "home_win_probability": 0.55,
                            "away_win_probability": 0.45,
                            "risk_score": 5,
                            "risk_level": "Moderate",
                            "reasons": [],
                            "odds_available": True,
                            "sportsbook": "DraftKings",
                            "home_odds": -125,
                            "away_odds": 105,
                            "home_implied_probability": 0.5556,
                            "away_implied_probability": 0.4878,
                            "market_home_probability": 0.5322,
                            "market_away_probability": 0.4678,
                            "market_adjusted_home_probability": 0.5447,
                            "market_adjusted_away_probability": 0.4553,
                            "home_edge": 0.0178,
                            "away_edge": -0.0178,
                            "model_edge": 0.0178,
                            "value_side": "NYK",
                            "value_rating": "Small Edge",
                            "sportsbook_count": 2,
                            "available_sportsbooks": ["DraftKings", "FanDuel"],
                            "odds_snapshot_timestamp": "2026-04-13T09:00:00-04:00",
                            "prediction_snapshot_timestamp": "2026-04-13T09:00:00-04:00",
                            "model_market_agreement": True,
                        }
                    ],
                    "LOCAL",
                )

            def load_latest(self):
                return (
                    [
                        {
                            "game_id": "nba-game-1",
                            "game_date": "2026-04-13",
                            "home_team": "NYK",
                            "away_team": "BOS",
                            "predicted_winner": "NYK",
                            "home_win_probability": 0.55,
                            "away_win_probability": 0.45,
                        }
                    ],
                    "LOCAL",
                )

            def load_past(self):
                return ([], "LOCAL")

        espn_scores = pd.DataFrame(
            [
                {
                    "game_id": "espn-game-1",
                    "game_date": "2026-04-13",
                    "home_team": "NY",
                    "away_team": "BOS",
                    "home_points": 101,
                    "away_points": 99,
                    "status": "Final",
                    "actual_winner": "NY",
                }
            ]
        )

        with patch(
            "src.predictions.generate_predictions.fetch_espn_nba_scores_range",
            return_value=espn_scores,
        ):
            predictions = generate_espn_past_prediction_fallback(
                service=FakePredictionService(),
                store=StoreWithOddsSnapshot(),
                cutoff_date=date(2026, 5, 17),
                candidates=[],
            )

        self.assertEqual(len(predictions), 1)
        row = predictions[0]
        self.assertEqual(row["game_id"], "nba-game-1")
        self.assertEqual(row["result"], "Hit")
        self.assertEqual(row["prediction_status"], "completed")
        self.assertEqual(row["sportsbook"], "DraftKings")
        self.assertEqual(row["home_odds"], -125)
        self.assertEqual(row["market_home_probability"], 0.5322)
        self.assertEqual(row["sportsbook_count"], 2)
        self.assertEqual(row["available_sportsbooks"], ["DraftKings", "FanDuel"])
        self.assertEqual(row["odds_snapshot_timestamp"], "2026-04-13T09:00:00-04:00")
        self.assertEqual(
            row["prediction_snapshot_timestamp"],
            "2026-04-13T09:00:00-04:00",
        )
        self.assertIs(row["model_market_agreement"], True)

    def test_past_merge_is_idempotent_for_repeated_completed_rows(self) -> None:
        completed = {
            "game_id": "nba-game-1",
            "game_date": "2026-04-13",
            "result": "Hit",
            "prediction_status": "completed",
            "odds_available": True,
            "home_odds": -125,
        }

        merged = _merge_past_prediction_records([[completed], [dict(completed)]])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["home_odds"], -125)

    def test_existing_completed_past_record_is_not_overwritten(self) -> None:
        existing = {
            "game_id": "nba-game-1",
            "game_date": "2026-04-13",
            "result": "Hit",
            "prediction_status": "completed",
            "odds_available": True,
            "sportsbook": "OriginalBook",
            "home_odds": -125,
        }
        incoming = {
            "game_id": "nba-game-1",
            "game_date": "2026-04-13",
            "result": "Hit",
            "prediction_status": "completed",
            "odds_available": False,
            "sportsbook": None,
            "home_odds": None,
        }

        merged = _merge_past_prediction_records([[existing], [incoming]])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["sportsbook"], "OriginalBook")
        self.assertEqual(merged[0]["home_odds"], -125)
        self.assertIs(merged[0]["odds_available"], True)

    def test_completed_rows_without_odds_still_merge_correctly(self) -> None:
        incoming = {
            "game_id": "nba-game-2",
            "game_date": "2026-04-14",
            "result": "Miss",
            "prediction_status": "completed",
            "odds_available": False,
            "odds_unavailable_reason": "no odds available",
        }

        merged = _merge_past_prediction_records([[], [incoming]])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["result"], "Miss")
        self.assertIs(merged[0]["odds_available"], False)
        self.assertEqual(merged[0]["odds_unavailable_reason"], "no odds available")


if __name__ == "__main__":
    unittest.main()
