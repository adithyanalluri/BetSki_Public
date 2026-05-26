from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from src.data.fetch_schedule import (
    DEFAULT_LOOKAHEAD_DAYS,
    fetch_and_save_upcoming_games,
    infer_nba_season,
)


def fetch_upcoming_games(
    start_date: date | None = None,
    days: int = DEFAULT_LOOKAHEAD_DAYS,
    season: str | None = None,
) -> pd.DataFrame:
    """Fetch upcoming NBA games and save data/raw/upcoming_games.csv."""
    start_date = start_date or date.today()
    end_date = start_date + timedelta(days=days)
    return fetch_and_save_upcoming_games(
        start_date=start_date,
        end_date=end_date,
        season=season or infer_nba_season(start_date),
    )
