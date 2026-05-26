from __future__ import annotations

import unittest

from src.data.fetch_espn_scores import _normalize_espn_scoreboard


class EspnScoreNormalizationTests(unittest.TestCase):
    def test_normalizes_only_final_games(self) -> None:
        payload = {
            "events": [
                {
                    "id": "espn-final",
                    "competitions": [
                        {
                            "id": "espn-final-competition",
                            "status": {
                                "type": {
                                    "completed": True,
                                    "name": "STATUS_FINAL",
                                    "detail": "Final",
                                }
                            },
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "score": "101",
                                    "team": {"abbreviation": "NY"},
                                },
                                {
                                    "homeAway": "away",
                                    "score": "99",
                                    "team": {"abbreviation": "BOS"},
                                },
                            ],
                        }
                    ],
                },
                {
                    "id": "espn-pregame",
                    "competitions": [
                        {
                            "status": {
                                "type": {
                                    "completed": False,
                                    "state": "pre",
                                    "name": "STATUS_SCHEDULED",
                                }
                            },
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "score": "0",
                                    "team": {"abbreviation": "LAL"},
                                },
                                {
                                    "homeAway": "away",
                                    "score": "0",
                                    "team": {"abbreviation": "GS"},
                                },
                            ],
                        }
                    ],
                },
            ]
        }

        rows = _normalize_espn_scoreboard(payload, "2026-05-16")

        self.assertEqual(
            rows,
            [
                {
                    "game_id": "espn-final-competition",
                    "game_date": "2026-05-16",
                    "home_team": "NY",
                    "away_team": "BOS",
                    "home_points": 101,
                    "away_points": 99,
                    "status": "Final",
                    "actual_winner": "NY",
                }
            ],
        )


if __name__ == "__main__":
    unittest.main()
