from __future__ import annotations

import argparse
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterator

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import PROCESSED_DATA_DIR, RAW_DATA_DIR, USE_S3_STORAGE  # noqa: E402
from src.data.fetch_games import (  # noqa: E402
    EXPECTED_COLUMNS,
    fetch_team_game_logs,
    structure_game_rows,
)
from src.data.update_game_data import CLEAN_COLUMNS  # noqa: E402
from src.services.storage_service import StorageService  # noqa: E402


DEFAULT_SEASON = "2025-26"
DEFAULT_START_DATE = date(2025, 10, 1)
DEFAULT_CHUNK_DAYS = 7


def _parse_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def _date_chunks(
    start_date: date,
    end_date: date,
    chunk_days: int,
) -> Iterator[tuple[date, date]]:
    if chunk_days < 1:
        raise ValueError("chunk_days must be at least 1.")
    if end_date < start_date:
        raise ValueError("end_date must be greater than or equal to start_date.")

    chunk_start = start_date
    while chunk_start <= end_date:
        chunk_end = min(chunk_start + timedelta(days=chunk_days - 1), end_date)
        yield chunk_start, chunk_end
        chunk_start = chunk_end + timedelta(days=1)


def _empty_completed_games() -> pd.DataFrame:
    return pd.DataFrame(columns=EXPECTED_COLUMNS)


def _normalize_completed_games(games: pd.DataFrame) -> pd.DataFrame:
    if games.empty:
        return _empty_completed_games()

    missing_columns = set(EXPECTED_COLUMNS).difference(games.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Completed game data is missing required columns: {missing}")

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


def _load_existing_raw_games(season: str) -> pd.DataFrame:
    season_slug = season.replace("-", "_")
    raw_path = RAW_DATA_DIR / f"games_{season_slug}.csv"
    if not raw_path.exists():
        print(f"No existing local raw baseline found at {raw_path}.")
        return _empty_completed_games()

    print(f"Loading existing local raw baseline: {raw_path}")
    games = pd.read_csv(raw_path, dtype={"game_id": str})
    games = _normalize_completed_games(games)
    print(f"Existing local rows loaded: {len(games)}")
    return games


def _build_clean_completed_games(games: pd.DataFrame) -> pd.DataFrame:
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
    return clean_games.loc[:, CLEAN_COLUMNS]


def _save_baseline_files(games: pd.DataFrame, season: str) -> dict[str, object]:
    season_slug = season.replace("-", "_")
    raw_path = RAW_DATA_DIR / f"games_{season_slug}.csv"
    clean_path = PROCESSED_DATA_DIR / f"clean_games_{season_slug}.csv"

    raw_path.parent.mkdir(parents=True, exist_ok=True)
    clean_path.parent.mkdir(parents=True, exist_ok=True)

    games.to_csv(raw_path, index=False)
    clean_games = _build_clean_completed_games(games)
    clean_games.to_csv(clean_path, index=False, date_format="%Y-%m-%d")

    storage = StorageService()
    storage.save_file(raw_path, "raw")
    raw_save_source = storage.last_save_source
    storage.save_file(clean_path, "processed")
    clean_save_source = storage.last_save_source

    if USE_S3_STORAGE and {raw_save_source, clean_save_source} != {"S3"}:
        raise RuntimeError(
            "Bootstrap files were created locally, but S3 upload did not complete. "
            f"raw_source={raw_save_source}, clean_source={clean_save_source}"
        )

    return {
        "raw_path": raw_path,
        "clean_path": clean_path,
        "clean_rows": int(len(clean_games)),
        "raw_save_source": raw_save_source,
        "clean_save_source": clean_save_source,
    }


def _fetch_completed_chunk(
    season: str,
    chunk_start: date,
    chunk_end: date,
) -> pd.DataFrame:
    print(f"\nFetching chunk {chunk_start} through {chunk_end}")
    team_games = fetch_team_game_logs(
        season,
        date_from=chunk_start,
        date_to=chunk_end,
    )
    if team_games.empty:
        print("Chunk returned no team-game rows.")
        return _empty_completed_games()

    games = structure_game_rows(team_games, season)
    print(f"Chunk completed game rows structured: {len(games)}")
    return games


def bootstrap_completed_games(
    season: str = DEFAULT_SEASON,
    start_date: date = DEFAULT_START_DATE,
    end_date: date | None = None,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    include_existing: bool = True,
) -> dict[str, object]:
    end_date = end_date or date.today()
    chunked_games: list[pd.DataFrame] = []

    if include_existing:
        chunked_games.append(_load_existing_raw_games(season))

    for chunk_start, chunk_end in _date_chunks(start_date, end_date, chunk_days):
        chunked_games.append(_fetch_completed_chunk(season, chunk_start, chunk_end))

    games = _normalize_completed_games(pd.concat(chunked_games, ignore_index=True))
    if games.empty:
        raise RuntimeError(
            f"No completed games were bootstrapped for {season} "
            f"from {start_date} through {end_date}."
        )

    print("\nBootstrap summary")
    print(f"Season: {season}")
    print(f"Date range: {start_date} through {end_date}")
    print(f"Final raw completed game rows: {len(games)}")
    print(f"Latest completed game date: {games['game_date'].max()}")

    saved = _save_baseline_files(games, season)

    return {
        "status": "success",
        "season": season,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "chunk_days": chunk_days,
        "rows": int(len(games)),
        "clean_rows": saved["clean_rows"],
        "raw_path": str(saved["raw_path"]),
        "clean_path": str(saved["clean_path"]),
        "raw_save_source": saved["raw_save_source"],
        "clean_save_source": saved["clean_save_source"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "One-time chunked bootstrap for a completed-games season baseline. "
            "Set USE_S3_STORAGE=true to upload the raw and clean files to S3."
        )
    )
    parser.add_argument("--season", default=DEFAULT_SEASON, help="NBA season slug.")
    parser.add_argument(
        "--start-date",
        type=_parse_date,
        default=DEFAULT_START_DATE,
        help="First date to fetch in YYYY-MM-DD format.",
    )
    parser.add_argument(
        "--end-date",
        type=_parse_date,
        default=date.today(),
        help="Last date to fetch in YYYY-MM-DD format. Defaults to today.",
    )
    parser.add_argument(
        "--chunk-days",
        type=int,
        default=DEFAULT_CHUNK_DAYS,
        help="Number of calendar days per nba_api request.",
    )
    parser.add_argument(
        "--ignore-existing",
        action="store_true",
        help="Do not merge any existing local raw season file before saving.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = bootstrap_completed_games(
        season=args.season,
        start_date=args.start_date,
        end_date=args.end_date,
        chunk_days=args.chunk_days,
        include_existing=not args.ignore_existing,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
