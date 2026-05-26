from __future__ import annotations

from datetime import date
import unittest
from unittest.mock import call, patch

import pandas as pd

from src.data.fetch_completed_games import (
    _completed_game_fetch_chunks,
    _fetch_completed_game_logs_in_chunks,
    _incremental_fetch_range,
)


class IncrementalFetchRangeTests(unittest.TestCase):
    def test_catches_up_after_long_gap(self) -> None:
        existing_games = pd.DataFrame(
            {
                "game_date": ["2026-04-12"],
            }
        )

        fetch_start, fetch_end = _incremental_fetch_range(
            existing_games,
            as_of_date=date(2026, 5, 16),
        )

        self.assertEqual(fetch_start, date(2026, 4, 9))
        self.assertEqual(fetch_end, date(2026, 5, 16))


class CompletedGameChunkFetchTests(unittest.TestCase):
    def test_completed_game_fetch_chunks_use_seven_day_windows(self) -> None:
        chunks = _completed_game_fetch_chunks(
            date(2026, 4, 9),
            date(2026, 4, 23),
        )

        self.assertEqual(
            chunks,
            [
                (date(2026, 4, 9), date(2026, 4, 15)),
                (date(2026, 4, 16), date(2026, 4, 22)),
                (date(2026, 4, 23), date(2026, 4, 23)),
            ],
        )

    def test_chunk_fetch_continues_after_failed_chunk_when_partial_allowed(
        self,
    ) -> None:
        first_chunk = pd.DataFrame({"GAME_ID": ["001"]})
        third_chunk = pd.DataFrame({"GAME_ID": ["003"]})

        with patch(
            "src.data.fetch_completed_games.fetch_team_game_logs",
            side_effect=[
                first_chunk,
                RuntimeError("bad nba_api response"),
                third_chunk,
            ],
        ) as fetch_logs:
            team_games = _fetch_completed_game_logs_in_chunks(
                "2025-26",
                fetch_start=date(2026, 4, 9),
                fetch_end=date(2026, 4, 23),
                allow_partial=True,
            )

        self.assertEqual(team_games["GAME_ID"].tolist(), ["001", "003"])
        self.assertEqual(
            fetch_logs.call_args_list,
            [
                call("2025-26", date_from=date(2026, 4, 9), date_to=date(2026, 4, 15)),
                call("2025-26", date_from=date(2026, 4, 16), date_to=date(2026, 4, 22)),
                call("2025-26", date_from=date(2026, 4, 23), date_to=date(2026, 4, 23)),
            ],
        )

    def test_chunk_fetch_raises_when_chunk_fails_without_partial_data(self) -> None:
        with patch(
            "src.data.fetch_completed_games.fetch_team_game_logs",
            side_effect=RuntimeError("bad nba_api response"),
        ):
            with self.assertRaises(RuntimeError):
                _fetch_completed_game_logs_in_chunks(
                    "2025-26",
                    fetch_start=date(2026, 4, 9),
                    fetch_end=date(2026, 4, 15),
                    allow_partial=False,
                )


if __name__ == "__main__":
    unittest.main()
