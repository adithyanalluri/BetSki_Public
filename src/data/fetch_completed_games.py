from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from config import RAW_DATA_DIR
from src.data.fetch_games import (
    EXPECTED_COLUMNS,
    fetch_team_game_logs,
    save_raw_games,
    structure_game_rows,
)
from src.data.fetch_schedule import infer_nba_season
from src.services.storage_service import StorageService


INCREMENTAL_COMPLETED_GAME_OVERLAP_DAYS = 3
COMPLETED_GAME_FETCH_CHUNK_DAYS = 7


def fetch_completed_games(
    target_date: date | None = None,
    season: str | None = None,
) -> pd.DataFrame:
    """Fetch completed NBA games for one date and return normalized game rows."""
    target_date = target_date or date.today() - timedelta(days=1)
    season = season or infer_nba_season(target_date)

    team_games = fetch_team_game_logs(
        season,
        date_from=target_date,
        date_to=target_date,
    )
    games = _structure_completed_game_rows(team_games, season)
    game_dates = pd.to_datetime(games["game_date"], errors="coerce").dt.date
    games = games.loc[game_dates.eq(target_date)].copy()
    games["game_date"] = games["game_date"].astype(str)
    return games.reset_index(drop=True)


def fetch_and_save_completed_season(
    as_of_date: date | None = None,
    season: str | None = None,
) -> pd.DataFrame:
    """Incrementally fetch current season completed games and save raw season CSV."""
    as_of_date = as_of_date or date.today()
    season = season or infer_nba_season(as_of_date)

    existing_games = _load_existing_completed_games(season)
    existing_rows = len(existing_games)
    print(f"Existing completed game rows loaded: {existing_rows}")

    fetch_range = _incremental_fetch_range(existing_games, as_of_date)
    if fetch_range is None:
        raise RuntimeError(
            f"No existing completed-game baseline found for {season}. "
            "Run src.jobs.bootstrap_completed_games before daily refresh."
    )

    fetch_start, fetch_end = fetch_range
    print(
        "Incremental completed-game overlap days: "
        f"{INCREMENTAL_COMPLETED_GAME_OVERLAP_DAYS}"
    )
    print(f"Fetching completed games from {fetch_start} through {fetch_end}.")
    team_games = _fetch_completed_game_logs_in_chunks(
        season,
        fetch_start=fetch_start,
        fetch_end=fetch_end,
        allow_partial=not existing_games.empty,
    )

    fetched_games = _completed_games_through_date(
        _structure_completed_game_rows(team_games, season),
        fetch_end,
    )
    print(f"New/recent completed game rows fetched: {len(fetched_games)}")

    new_game_ids = set(fetched_games["game_id"]).difference(existing_games["game_id"])
    games = _merge_completed_games(existing_games, fetched_games)
    print(f"New completed game rows merged: {len(new_game_ids)}")
    print(f"Final completed game dataset size: {len(games)}")

    if games.empty:
        raise ValueError(
            f"No completed games found for season {season} through {as_of_date}."
        )

    save_raw_games(games, season)
    return games.reset_index(drop=True)


def _season_raw_path(season: str) -> Path:
    season_slug = season.replace("-", "_")
    return RAW_DATA_DIR / f"games_{season_slug}.csv"


def _structure_completed_game_rows(team_games: pd.DataFrame, season: str) -> pd.DataFrame:
    if team_games.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    return structure_game_rows(team_games, season)


def _load_existing_completed_games(season: str) -> pd.DataFrame:
    raw_path = _season_raw_path(season)
    try:
        local_path = StorageService().load_file(str(raw_path), "raw")
    except FileNotFoundError:
        print(f"No existing completed game dataset found at {raw_path}.")
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    games = pd.read_csv(local_path, dtype={"game_id": str})
    games = _normalize_completed_games(games)
    if games.empty:
        print(f"Existing completed game dataset is empty: {local_path}")
    else:
        latest_date = pd.to_datetime(games["game_date"], errors="coerce").max().date()
        print(f"Latest existing completed game date: {latest_date}")
    return games


def _incremental_fetch_range(
    existing_games: pd.DataFrame,
    as_of_date: date,
) -> tuple[date, date] | None:
    if existing_games.empty:
        return None

    latest_existing_date = pd.to_datetime(
        existing_games["game_date"],
        errors="coerce",
    ).max()
    if pd.isna(latest_existing_date):
        return None

    latest_date = latest_existing_date.date()
    fetch_start = latest_date - timedelta(days=INCREMENTAL_COMPLETED_GAME_OVERLAP_DAYS)
    fetch_end = as_of_date
    return min(fetch_start, fetch_end), fetch_end


def _completed_game_fetch_chunks(
    fetch_start: date,
    fetch_end: date,
    chunk_days: int = COMPLETED_GAME_FETCH_CHUNK_DAYS,
) -> list[tuple[date, date]]:
    chunk_days = max(1, int(chunk_days))
    chunks = []
    chunk_start = fetch_start
    while chunk_start <= fetch_end:
        chunk_end = min(
            chunk_start + timedelta(days=chunk_days - 1),
            fetch_end,
        )
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


def _fetch_completed_game_logs_in_chunks(
    season: str,
    fetch_start: date,
    fetch_end: date,
    allow_partial: bool,
) -> pd.DataFrame:
    chunk_frames = []
    failed_chunks = []

    for chunk_start, chunk_end in _completed_game_fetch_chunks(fetch_start, fetch_end):
        print(f"Fetching completed games chunk {chunk_start} through {chunk_end}")
        try:
            chunk_frames.append(
                fetch_team_game_logs(
                    season,
                    date_from=chunk_start,
                    date_to=chunk_end,
                )
            )
        except Exception as exc:  # noqa: BLE001
            failed_chunks.append((chunk_start, chunk_end, exc))
            print(
                "Completed games chunk failed "
                f"{chunk_start} through {chunk_end}: {exc}"
            )
            if not allow_partial:
                raise RuntimeError(
                    "Completed games chunk failed and no existing completed-game "
                    "data is available."
                ) from exc

    if chunk_frames:
        return pd.concat(chunk_frames, ignore_index=True)

    if failed_chunks:
        failed_ranges = ", ".join(
            f"{chunk_start} through {chunk_end}"
            for chunk_start, chunk_end, _ in failed_chunks
        )
        message = f"All completed-game chunks failed: {failed_ranges}"
        if not allow_partial:
            raise RuntimeError(message)
        print(f"{message}. Keeping existing completed-game data only.")

    return pd.DataFrame()


def _completed_games_through_date(games: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    games = _normalize_completed_games(games)
    if games.empty:
        return games

    game_dates = pd.to_datetime(games["game_date"], errors="coerce").dt.date
    return games.loc[game_dates.le(as_of_date)].reset_index(drop=True)


def _merge_completed_games(
    existing_games: pd.DataFrame,
    fetched_games: pd.DataFrame,
) -> pd.DataFrame:
    merged = pd.concat([existing_games, fetched_games], ignore_index=True)
    return _normalize_completed_games(merged)


def _normalize_completed_games(games: pd.DataFrame) -> pd.DataFrame:
    if games.empty:
        return pd.DataFrame(columns=EXPECTED_COLUMNS)

    missing_columns = set(EXPECTED_COLUMNS).difference(games.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Completed game dataset is missing required columns: {missing}")

    normalized = games.loc[:, EXPECTED_COLUMNS].copy()
    normalized["game_id"] = normalized["game_id"].astype(str)
    normalized["game_date"] = pd.to_datetime(normalized["game_date"], errors="coerce")
    normalized["home_points"] = pd.to_numeric(normalized["home_points"], errors="coerce")
    normalized["away_points"] = pd.to_numeric(normalized["away_points"], errors="coerce")
    normalized["season"] = normalized["season"].astype(str)
    normalized = normalized.dropna(subset=EXPECTED_COLUMNS)
    normalized = normalized.drop_duplicates(subset=["game_id"], keep="last")
    normalized = normalized.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    normalized["game_date"] = normalized["game_date"].dt.date.astype(str)
    normalized["home_points"] = normalized["home_points"].astype("int64")
    normalized["away_points"] = normalized["away_points"].astype("int64")
    return normalized
