from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

from src.data.build_dataset import build_dataset
from src.data.fetch_completed_games import fetch_and_save_completed_season
from src.data.fetch_schedule import infer_nba_season
from src.data.fetch_upcoming_games import fetch_upcoming_games
from src.features.build_features import save_feature_dataset
from src.features.build_future_features import save_future_features
from src.services.storage_service import StorageService


CLEAN_COLUMNS = [
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_points",
    "away_points",
    "season",
    "home_win",
]


def _save_clean_completed_games(games: pd.DataFrame, season: str) -> Path:
    from config import PROCESSED_DATA_DIR

    clean_games = games.copy()
    clean_games["game_id"] = clean_games["game_id"].astype(str)
    clean_games["game_date"] = pd.to_datetime(clean_games["game_date"], errors="coerce")
    clean_games["home_points"] = pd.to_numeric(
        clean_games["home_points"],
        errors="coerce",
    )
    clean_games["away_points"] = pd.to_numeric(
        clean_games["away_points"],
        errors="coerce",
    )
    clean_games["season"] = clean_games["season"].astype(str)
    clean_games["home_win"] = (
        clean_games["home_points"] > clean_games["away_points"]
    ).astype(int)
    clean_games = clean_games.dropna(subset=CLEAN_COLUMNS)
    clean_games = clean_games.drop_duplicates(subset=["game_id"], keep="first")
    clean_games = clean_games.sort_values(["game_date", "game_id"]).reset_index(drop=True)

    season_slug = season.replace("-", "_")
    output_path = PROCESSED_DATA_DIR / f"clean_games_{season_slug}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean_games.loc[:, CLEAN_COLUMNS].to_csv(
        output_path,
        index=False,
        date_format="%Y-%m-%d",
    )
    StorageService().save_file(output_path, "processed")
    return output_path


def update_game_data(
    run_date: date | None = None,
    lookahead_days: int = 2,
    season: str | None = None,
) -> dict[str, object]:
    """Refresh raw game data and rebuild feature datasets for predictions."""
    run_date = run_date or date.today()
    season = season or infer_nba_season(run_date)

    completed_games = fetch_and_save_completed_season(as_of_date=run_date, season=season)

    # save_raw_games writes the merged current-season file to this conventional
    # path, so cleaning it keeps all_games.csv current without a full refetch.
    from config import RAW_DATA_DIR

    season_slug = season.replace("-", "_")
    raw_path = RAW_DATA_DIR / f"games_{season_slug}.csv"
    clean_path = _save_clean_completed_games(completed_games, season)

    all_games = build_dataset()
    feature_rows = save_feature_dataset()
    upcoming_games = fetch_upcoming_games(
        start_date=run_date,
        days=lookahead_days,
        season=season,
    )
    future_feature_rows = save_future_features()

    return {
        "season": season,
        "run_date": run_date.isoformat(),
        "raw_season_path": str(raw_path),
        "clean_season_path": str(clean_path),
        "completed_games_count": int(len(completed_games)),
        "all_games_count": int(len(all_games)),
        "feature_rows_count": int(len(feature_rows)),
        "upcoming_games_count": int(len(upcoming_games)),
        "future_feature_rows_count": int(len(future_feature_rows)),
    }
